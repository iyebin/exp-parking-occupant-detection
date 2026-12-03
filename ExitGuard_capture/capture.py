#!/usr/bin/env python3
"""ExitGuard 학습 데이터 촬영 (Pi 카메라 1대: NoIR imx708 / RGB ov5647). Pi에서 실행.

영상(mp4)을 녹화하면서 같은 카메라로 일정 간격 사진(JPEG)도 함께 저장한다.
picamera2 하나로 처리하므로 영상과 사진이 같은 화각·같은 시각 축이다.

    python3 capture.py --session s01 --seconds 60 --photo-every 1.0 --tag "앞좌석 1명, 주간"
    python3 capture.py --session s01 --seconds 0  --photo-every 2.0   # 사진만
    python3 capture.py --session s01 --seconds 30 --photo-every 0     # 영상만
    python3 capture.py --session s01 --manual                         # 수동: 표준입력 p=사진, q=끝 (영상은 q까지 계속)
    python3 capture.py --session s01 --manual --fps 15 --exposure-us 66666 --gain 4 --awb lock   # 어두운 지하주차장 예
    python3 capture.py --session s01 --manual --preview-port 8090 --model ~/models/v4_E2_640x192.onnx --crop 200,300,1100,570
                                                                      # 실시간 사람 검출 (detect.py 필요, onnxruntime·opencv)

저장: ~/dataset/<session>/<hostname>/
    video_<시각>.mp4 (또는 .h264)   photos/<시각>_<번호>.jpg   meta.json (설정·카메라 정보·사진별 노출값)
    det_<시각>.csv (--model 을 줬을 때: 검출할 때마다 시각·추론 시간·사람 박스)

실시간 검출 (--model)
- 화면에서 --crop 영역(창문 띠)만 잘라 모델 입력 비율(640x192 이면 3.33:1)에 맞게 넓힌 뒤 검출한다.
- 사진·영상은 원본 그대로 저장된다 (박스는 그려 넣지 않음). 박스는 미리보기 서버의 /det 로 보낸다.
- 수동 모드에서 표준입력 'c x1,y1,x2,y2' 로 자르기 영역을 바꿀 수 있다 ('c full' = 전체 화면).

주의
- psafe 노드가 카메라를 쓰는 중이면 열리지 않는다. 먼저 노드를 끈다.
- 사람 얼굴이 담긴 데이터다. GitHub 등 공개 저장소에 올리지 말 것.
- mp4 저장: PyAV(av 모듈) → ffmpeg → 원본 .h264 순으로 쓸 수 있는 것을 고른다.

어두운 곳(지하주차장 등) 노출
- --fps 를 낮추면 한 장을 더 오래 노출할 수 있다 (30fps 최대 약 33ms, 15fps 약 66ms, 10fps 약 100ms).
- 천장 조명 깜빡임(60Hz 전기 → 120Hz)을 피하려면 노출을 8333us의 배수로: 25000, 33333, 50000, 66666, 83333.
- --awb lock: 시작 후 자동 화이트밸런스가 자리 잡으면 그 값으로 고정 (세션 안에서 색이 바뀌지 않음).
  --awb 1.6,1.9 처럼 빨강,파랑 게인을 직접 줄 수도 있다. auto 는 계속 자동.
- 실제로 쓰인 노출·게인·색 게인은 meta 파일의 사진별 기록에 남는다.
"""

import argparse
import json
import os
import signal
import socket
import sys
import time
from datetime import datetime
from pathlib import Path


def pick_output(path_base: str):
    """mp4로 쓸 수 있으면 mp4, 아니면 .h264. (출력 객체, 파일 경로, 방식)"""
    try:
        from picamera2.outputs import PyavOutput
        import av  # noqa: F401
        p = path_base + ".mp4"
        return PyavOutput(p), p, "pyav-mp4"
    except Exception:
        pass
    try:
        import shutil
        from picamera2.outputs import FfmpegOutput
        if shutil.which("ffmpeg"):
            p = path_base + ".mp4"
            return FfmpegOutput(p), p, "ffmpeg-mp4"
    except Exception:
        pass
    from picamera2.outputs import FileOutput
    p = path_base + ".h264"
    return FileOutput(p), p, "raw-h264"


def start_preview_server(port: int, preview: dict, det_state: dict | None = None) -> None:
    """현재 화면을 MJPEG(multipart)로 내보낸다. PC의 manual.py 또는 브라우저에서 본다.
    /det 은 최근 검출 결과(JSON): 시각, 자르기 영역, 사람 박스(화면 픽셀), 추론 ms."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith("/det"):
                body = json.dumps(det_state or {}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last = None
            try:
                while True:
                    j = preview["jpg"]
                    if j is not None and j is not last:
                        last = j
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="세션 이름 (여러 Pi가 같은 이름을 쓰면 PC에서 묶어 모으기 쉽다)")
    ap.add_argument("--seconds", type=float, default=60, help="촬영 시간. 0이면 영상 없이 사진만 (그때는 --photo-count로 장수)")
    ap.add_argument("--photo-every", type=float, default=1.0, help="사진 간격(초). 0이면 사진 안 찍음")
    ap.add_argument("--photo-count", type=int, default=30, help="--seconds 0일 때 찍을 사진 장수")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--bitrate", type=int, default=8_000_000, help="영상 비트레이트 (bps)")
    ap.add_argument("--photo-width", type=int, default=0, help="사진 해상도 가로 (0이면 영상과 같음)")
    ap.add_argument("--photo-height", type=int, default=0)
    ap.add_argument("--hflip", action="store_true")
    ap.add_argument("--vflip", action="store_true", help="카메라를 거꾸로 달았으면 --hflip --vflip (180도)")
    ap.add_argument("--exposure-us", type=int, default=0, help="노출 고정(마이크로초). 0이면 자동")
    ap.add_argument("--gain", type=float, default=0, help="아날로그 게인 고정. 0이면 자동")
    ap.add_argument("--awb", default="auto", help="화이트밸런스: auto(자동) | lock(시작 후 자리 잡은 값으로 고정) | 빨강,파랑 게인 (예 1.6,1.9)")
    ap.add_argument("--settle", type=float, default=2.0, help="시작 후 자동 노출이 자리 잡을 때까지 기다리는 시간")
    ap.add_argument("--tag", default="", help="장면 메모 (예: '뒷좌석 아이 1명, 야간, 선팅 50%%')")
    ap.add_argument("--manual", action="store_true", help="수동 모드: 표준입력 한 줄 'p'=사진 1장, 'q'(또는 입력 끝)=종료. 시간·간격 무시")
    ap.add_argument("--no-video", action="store_true", help="수동 모드에서 영상 없이 사진만")
    ap.add_argument("--preview-port", type=int, default=0, help="미리보기 MJPEG 포트 (예 8090). http://<Pi>:<포트>/ 로 본다. 0이면 끔")
    ap.add_argument("--root", default=str(Path.home() / "dataset"))
    ap.add_argument("--model", default="", help="실시간 사람 검출용 ONNX (Pi 안의 경로). 비우면 검출 안 함")
    ap.add_argument("--crop", default="full", help="검출할 영역 x1,y1,x2,y2 (사진 픽셀) 또는 full. 모델 입력 비율로 자동으로 넓힘")
    ap.add_argument("--conf", type=float, default=0.45, help="사람으로 볼 최소 점수")
    ap.add_argument("--iou", type=float, default=0.5, help="겹친 박스 합치기 기준 (NMS)")
    ap.add_argument("--threads", type=int, default=3, help="검출에 쓸 CPU 코어 수 (Pi 4 는 4개)")
    a = ap.parse_args()
    awb = a.awb.strip().lower()
    awb_gains = None
    if awb not in ("auto", "lock"):
        try:
            awb_gains = tuple(float(x) for x in awb.replace(" ", "").split(","))
            assert len(awb_gains) == 2 and all(g > 0 for g in awb_gains)
        except Exception:
            ap.error("--awb 는 auto, lock, 또는 '빨강,파랑' 게인 두 숫자 (예 1.6,1.9)")

    from libcamera import Transform
    from picamera2 import Picamera2
    from picamera2.encoders import H264Encoder

    host = socket.gethostname()
    out_dir = Path(a.root) / a.session / host
    (out_dir / "photos").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    cam = Picamera2()
    model = cam.camera_properties.get("Model", "?")
    pw, ph = (a.photo_width or a.width), (a.photo_height or a.height)
    frame_us = int(round(1_000_000 / a.fps))
    controls = {"FrameDurationLimits": (frame_us, frame_us)}
    if a.exposure_us:
        if a.exposure_us > frame_us:
            print(f"[경고] 노출 {a.exposure_us}us 가 한 프레임({frame_us}us, {a.fps}fps)보다 길다 -> {frame_us}us 로 줄임. "
                  f"더 길게 하려면 --fps 를 낮출 것 (예 --fps {max(1, int(1_000_000 // a.exposure_us))})", flush=True)
            a.exposure_us = frame_us
        if a.exposure_us % 8333 > 20 and 8333 - a.exposure_us % 8333 > 20:
            print(f"[참고] 노출 {a.exposure_us}us 는 8333us 의 배수가 아님 -> 천장 조명 깜빡임(줄무늬·밝기 변화)이 생길 수 있음", flush=True)
        controls["ExposureTime"] = a.exposure_us
    if a.gain:
        controls["AnalogueGain"] = a.gain
    if awb_gains:
        controls["AwbEnable"] = False
        controls["ColourGains"] = awb_gains
    if a.width > pw or a.height > ph:
        ap.error("영상 해상도는 사진 해상도보다 클 수 없다 (영상은 보조 스트림 lores)")
    # 사진 = main(RGB888, JPEG로 저장), 영상 = lores(YUV420, H.264 인코더). 같은 센서 프레임에서 나온다
    cfg = cam.create_video_configuration(
        main={"size": (pw, ph), "format": "RGB888"},
        lores={"size": (a.width, a.height), "format": "YUV420"},
        encode="lores",
        transform=Transform(hflip=a.hflip, vflip=a.vflip),
        controls=controls,
    )
    cam.configure(cfg)
    actual = cam.camera_configuration()

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    meta = {
        "session": a.session, "host": host, "camera_model": model, "tag": a.tag, "started": stamp,
        "video": None, "video_size": [a.width, a.height], "fps": a.fps, "photo_size": [pw, ph],
        "hflip": a.hflip, "vflip": a.vflip, "exposure_us": a.exposure_us or "auto", "gain": a.gain or "auto",
        "awb": a.awb if not awb_gains else list(awb_gains),
        "sensor": str(actual.get("sensor")), "photos": [],
    }

    # 실시간 검출 준비
    det = None
    det_state = {"t": None, "boxes": [], "ms": None, "crop": None, "n": 0, "conf": a.conf}
    det_slot = {"frame": None, "t": None}
    if a.model:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from detect import Detector, fit_aspect
        det = Detector(os.path.expanduser(a.model), conf=a.conf, iou=a.iou, threads=a.threads)

        def parse_crop(txt):
            txt = txt.strip().lower()
            if txt in ("", "full"):
                return fit_aspect([0, 0, pw, ph], det.aspect, pw, ph)
            v = [float(x) for x in txt.replace(" ", "").split(",")]
            if len(v) != 4 or v[2] <= v[0] or v[3] <= v[1]:
                raise ValueError(txt)
            return fit_aspect(v, det.aspect, pw, ph)

        det_state["crop"] = parse_crop(a.crop)
        meta["detection"] = {"model": os.path.basename(a.model), "input": [det.w, det.h], "conf": a.conf, "iou": a.iou,
                             "crops": [{"t": 0, "crop": det_state["crop"]}]}
        print(f"[{host}] 검출 모델 {os.path.basename(a.model)} (입력 {det.w}x{det.h}), 자르기 {det_state['crop']}", flush=True)

    shots = []  # 수동 모드: 찍어야 할 사진 요청
    if a.manual:
        import threading

        def reader():
            for line in sys.stdin:
                c = line.strip().lower()
                if c.startswith("q"):
                    break
                if c.startswith("p"):
                    shots.append(1)
                elif c.startswith("c") and det:
                    try:
                        det_state["crop"] = parse_crop(c[1:])
                        meta["detection"]["crops"].append({"t": round(time.monotonic() - t0, 2), "crop": det_state["crop"]})
                        print(f"[{host}] 자르기 영역 -> {det_state['crop']}", flush=True)
                    except Exception:
                        print(f"[{host}] 자르기 영역을 못 읽음: {c!r}", flush=True)
            stop.update(flag=True)
        threading.Thread(target=reader, daemon=True).start()

    preview = {"jpg": None, "next": 0.0}
    if a.preview_port:
        start_preview_server(a.preview_port, preview, det_state)

    t0 = time.monotonic()
    det_log = None
    if det:
        import csv
        import threading
        det_log = open(out_dir / f"det_{stamp}.csv", "w", newline="", encoding="utf-8")
        det_csv = csv.writer(det_log)
        det_csv.writerow(["t", "infer_ms", "crop", "n_person", "top_score", "boxes"])

        def det_worker():
            while not stop["flag"]:
                fr = det_slot["frame"]
                if fr is None:
                    time.sleep(0.005)
                    continue
                try:
                    crop = det_state["crop"]
                    boxes, ms = det(fr, crop)
                    det_state.update(t=det_slot["t"], boxes=boxes, ms=round(ms, 1), n=det_state["n"] + 1)
                    det_csv.writerow([det_slot["t"], round(ms, 1), " ".join(map(str, crop)), len(boxes),
                                      boxes[0][4] if boxes else 0, json.dumps(boxes)])
                except Exception as e:
                    print(f"[{host}] 검출 오류: {e}", flush=True)
                    time.sleep(0.5)
                det_slot["frame"] = None
        threading.Thread(target=det_worker, daemon=True).start()

    cam.start()
    time.sleep(a.settle)
    if awb == "lock":
        cg = cam.capture_metadata().get("ColourGains")
        if cg:
            cam.set_controls({"AwbEnable": False, "ColourGains": tuple(cg)})
            meta["awb"] = ["lock", round(cg[0], 3), round(cg[1], 3)]
            print(f"[{host}] 화이트밸런스 고정: 빨강 {cg[0]:.2f}, 파랑 {cg[1]:.2f}", flush=True)
            time.sleep(0.3)
        else:
            print(f"[{host}] 화이트밸런스 값을 못 읽음 -> 자동으로 둠", flush=True)
    md0 = cam.capture_metadata()
    print(f"[{host}] 시작 노출 {md0.get('ExposureTime')}us, 게인 {md0.get('AnalogueGain', 0):.2f}, "
          f"{a.fps}fps (노출 {'고정' if a.exposure_us else '자동'}, 게인 {'고정' if a.gain else '자동'})", flush=True)
    video_path = None
    if (a.manual and not a.no_video) or (not a.manual and a.seconds > 0):
        output, video_path, how = pick_output(str(out_dir / f"video_{stamp}"))
        cam.start_encoder(H264Encoder(bitrate=a.bitrate), output)
        meta["video"], meta["video_writer"] = os.path.basename(video_path), how
        print(f"[{host}] {model} 녹화 시작 ({how}) -> {video_path}", flush=True)

    if a.manual:
        print(f"[{host}] {model} 준비됨 (수동 촬영, 영상 {'없음' if a.no_video else '녹화 중'})", flush=True)
    t0 = time.monotonic()  # 녹화 시작 기준으로 다시 잡음
    next_photo = t0
    n = 0
    try:
        while not stop["flag"]:
            now = time.monotonic()
            need_prev = a.preview_port and now >= preview["next"]
            need_det = det is not None and det_slot["frame"] is None     # 검출기가 쉬고 있으면 새 화면을 넘김
            if need_prev or need_det:
                arr = cam.capture_array("main")
                if need_det:
                    det_slot["t"] = round(now - t0, 3)
                    det_slot["frame"] = arr
                if need_prev:
                    preview["next"] = now + 0.1  # 약 10 fps
                    import numpy as np
                    import simplejpeg
                    step = max(1, arr.shape[1] // 640)
                    preview["jpg"] = simplejpeg.encode_jpeg(np.ascontiguousarray(arr[::step, ::step]), quality=70, colorspace="BGR")
            if a.manual:
                if shots:
                    shots.pop()
                    name = f"{datetime.now().strftime('%H%M%S_%f')[:-3]}_{n:04d}.jpg"
                    req = cam.capture_request()
                    try:
                        req.save("main", str(out_dir / "photos" / name))
                        md = req.get_metadata()
                    finally:
                        req.release()
                    meta["photos"].append({"file": name, "t": round(now - t0, 3),
                                           "exposure_us": md.get("ExposureTime"), "gain": round(md.get("AnalogueGain", 0), 2),
                                           "lux": round(md.get("Lux", 0), 1),
                                           "colour_gains": [round(g, 3) for g in md.get("ColourGains", ())],
                                           **({"det_top_score": det_state["boxes"][0][4] if det_state["boxes"] else 0,
                                               "det_boxes": det_state["boxes"], "det_t": det_state["t"]} if det else {})})
                    n += 1
                    print(f"[{host}] 사진 {n}", flush=True)
                time.sleep(0.01)
                continue
            if a.seconds > 0 and now - t0 >= a.seconds:
                break
            if a.seconds <= 0 and n >= a.photo_count:
                break
            if a.photo_every > 0 and now >= next_photo:
                name = f"{datetime.now().strftime('%H%M%S_%f')[:-3]}_{n:04d}.jpg"
                req = cam.capture_request()
                try:
                    req.save("main", str(out_dir / "photos" / name))
                    md = req.get_metadata()
                finally:
                    req.release()
                meta["photos"].append({"file": name, "t": round(now - t0, 3),
                                       "exposure_us": md.get("ExposureTime"), "gain": round(md.get("AnalogueGain", 0), 2),
                                       "lux": round(md.get("Lux", 0), 1),
                                           "colour_gains": [round(g, 3) for g in md.get("ColourGains", ())],
                                           **({"det_top_score": det_state["boxes"][0][4] if det_state["boxes"] else 0,
                                               "det_boxes": det_state["boxes"], "det_t": det_state["t"]} if det else {})})
                n += 1
                next_photo += a.photo_every
            time.sleep(0.01)
    finally:
        if video_path:
            cam.stop_encoder()
        cam.stop()
        cam.close()
        meta["duration_s"] = round(time.monotonic() - t0, 2)
        if det:
            stop["flag"] = True
            time.sleep(0.2)
            det_log.close()
            meta["detection"]["frames"] = det_state["n"]
            meta["detection"]["det_fps"] = round(det_state["n"] / max(meta["duration_s"], 1e-6), 2)
            print(f"[{host}] 검출 {det_state['n']}회, 평균 {meta['detection']['det_fps']} fps", flush=True)
        meta["photo_count"] = n
        (out_dir / f"meta_{stamp}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{host}] 끝: {meta['duration_s']} s, 사진 {n}장, 영상 {meta['video'] or '없음'} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
