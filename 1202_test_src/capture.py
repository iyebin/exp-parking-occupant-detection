#!/usr/bin/env python3
"""ExitGuard 학습 데이터 촬영 (Pi 카메라 1대: NoIR imx708 / RGB ov5647). Pi에서 실행.

영상(mp4)을 녹화하면서 같은 카메라로 일정 간격 사진(JPEG)도 함께 저장한다.
picamera2 하나로 처리하므로 영상과 사진이 같은 화각·같은 시각 축이다.

    python3 capture.py --session s01 --seconds 60 --photo-every 1.0 --tag "앞좌석 1명, 주간"
    python3 capture.py --session s01 --seconds 0  --photo-every 2.0   # 사진만
    python3 capture.py --session s01 --seconds 30 --photo-every 0     # 영상만
    python3 capture.py --session s01 --manual                         # 수동: 표준입력 p=사진, q=끝 (영상은 q까지 계속)

저장: ~/dataset/<session>/<hostname>/
    video_<시각>.mp4 (또는 .h264)   photos/<시각>_<번호>.jpg   meta.json (설정·카메라 정보·사진별 노출값)

주의
- psafe 노드가 카메라를 쓰는 중이면 열리지 않는다. 먼저 노드를 끈다.
- 사람 얼굴이 담긴 데이터다. GitHub 등 공개 저장소에 올리지 말 것.
- mp4 저장: PyAV(av 모듈) → ffmpeg → 원본 .h264 순으로 쓸 수 있는 것을 고른다.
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


def start_preview_server(port: int, preview: dict) -> None:
    """현재 화면을 MJPEG(multipart)로 내보낸다. PC의 manual.py 또는 브라우저에서 본다."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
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
    ap.add_argument("--settle", type=float, default=2.0, help="시작 후 자동 노출이 자리 잡을 때까지 기다리는 시간")
    ap.add_argument("--tag", default="", help="장면 메모 (예: '뒷좌석 아이 1명, 야간, 선팅 50%%')")
    ap.add_argument("--manual", action="store_true", help="수동 모드: 표준입력 한 줄 'p'=사진 1장, 'q'(또는 입력 끝)=종료. 시간·간격 무시")
    ap.add_argument("--no-video", action="store_true", help="수동 모드에서 영상 없이 사진만")
    ap.add_argument("--preview-port", type=int, default=0, help="미리보기 MJPEG 포트 (예 8090). http://<Pi>:<포트>/ 로 본다. 0이면 끔")
    ap.add_argument("--root", default=str(Path.home() / "dataset"))
    a = ap.parse_args()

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
        controls["ExposureTime"] = a.exposure_us
    if a.gain:
        controls["AnalogueGain"] = a.gain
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
        "sensor": str(actual.get("sensor")), "photos": [],
    }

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
            stop.update(flag=True)
        threading.Thread(target=reader, daemon=True).start()

    preview = {"jpg": None, "next": 0.0}
    if a.preview_port:
        start_preview_server(a.preview_port, preview)

    cam.start()
    time.sleep(a.settle)
    video_path = None
    if (a.manual and not a.no_video) or (not a.manual and a.seconds > 0):
        output, video_path, how = pick_output(str(out_dir / f"video_{stamp}"))
        cam.start_encoder(H264Encoder(bitrate=a.bitrate), output)
        meta["video"], meta["video_writer"] = os.path.basename(video_path), how
        print(f"[{host}] {model} 녹화 시작 ({how}) -> {video_path}", flush=True)

    if a.manual:
        print(f"[{host}] {model} 준비됨 (수동 촬영, 영상 {'없음' if a.no_video else '녹화 중'})", flush=True)
    t0 = time.monotonic()
    next_photo = t0
    n = 0
    try:
        while not stop["flag"]:
            now = time.monotonic()
            if a.preview_port and now >= preview["next"]:
                preview["next"] = now + 0.1  # 약 10 fps
                import numpy as np
                import simplejpeg
                arr = cam.capture_array("main")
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
                                           "lux": round(md.get("Lux", 0), 1)})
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
                                       "lux": round(md.get("Lux", 0), 1)})
                n += 1
                next_photo += a.photo_every
            time.sleep(0.01)
    finally:
        if video_path:
            cam.stop_encoder()
        cam.stop()
        cam.close()
        meta["duration_s"] = round(time.monotonic() - t0, 2)
        meta["photo_count"] = n
        (out_dir / f"meta_{stamp}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{host}] 끝: {meta['duration_s']} s, 사진 {n}장, 영상 {meta['video'] or '없음'} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
