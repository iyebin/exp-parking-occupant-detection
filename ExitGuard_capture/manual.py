#!/usr/bin/env python3
"""수동 촬영 (Windows PC에서): 스페이스바 = 선택한 Pi 전부에서 사진 1장 동시에, q/Esc = 끝내고 PC로 가져오기.

    python manual.py <세션> [대상 "A B" (비우면 pis.txt 전부)] [--no-video] [--tag "메모"]
                     [--fps 15] [--exposure-us 66666] [--gain 4] [--awb lock]

노출 설정(비우면 자동): 어두운 지하주차장은 --fps 15 --exposure-us 66666 --gain 4 --awb lock 부터 시작.
노출은 8333의 배수(25000, 33333, 50000, 66666, 83333)로 하면 천장 조명 깜빡임이 덜하다.

영상은 시작부터 q까지 계속 녹화된다(--no-video면 사진만). 모은 곳: ai_pj1/dataset/<세션>/<호스트>/

실시간 검출 (--model v4_E2_640x192.onnx : Pi의 ~/models/ 안 파일 이름. 먼저 "4_model_setup.bat")
- 미리보기에 노란 사각형 = 검출 영역(자르기), 초록 박스 = 사람, 위쪽 글자 = 최근 6번 중 사람이 나온 횟수
- 마우스로 미리보기 위를 끌면 그 카메라의 검출 영역이 바뀐다 (모델 비율 3.33:1 로 자동으로 넓힘).
  정한 영역은 crop.json 에 저장되어 다음 실행 때도 쓴다. r = 전체 화면 가운데 띠로 되돌림
- 스페이스 = 사진(원본, 박스 없음) + 박스가 그려진 미리보기 화면을 screens/ 에 저장. s = 화면만 저장
"""
import argparse, collections, json, msvcrt, os, re, subprocess, sys, threading, time, urllib.request

import cv2
import numpy as np
from pathlib import Path

def load_pis(path=Path(__file__).resolve().parent / "pis.txt"):
    """pis.txt 의 '카메라이름=IP' 줄을 읽는다. 순서 유지."""
    ips = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = [x.strip() for x in line.split("=", 1)]
            if k and v:
                ips[k.upper()] = v
    if not ips:
        sys.exit(f"{path.name} 에 Pi 주소가 없음 (예: A=10.24.111.82)")
    return ips


IP = load_pis()
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new"]
HERE = Path(__file__).resolve().parent
PORT = 8090
MAIN_W, MAIN_H = 1280, 960        # Pi 사진 크기 (검출 좌표 기준)
TILE_W, TILE_H = 480, 360         # 미리보기 칸 크기
SC = TILE_W / MAIN_W              # 사진 좌표 → 미리보기 좌표
N_WIN, K_ON = 6, 3                # 최근 6번 검출 중 3번 이상 사람 → PERSON
CROP_FILE = HERE / "crop.json"
# Pi 쪽 파이썬: 모델용 가상환경(~/eg)이 있으면 그걸, 없으면 시스템 python3
PY = '$( [ -x ~/eg/bin/python3 ] && echo ~/eg/bin/python3 || echo python3 )'
frames = {}  # 대상 -> 최근 미리보기 (BGR)
dets = {}    # 대상 -> 최근 검출 결과 (Pi /det)
hist = {}    # 대상 -> 최근 N_WIN 번 사람 있었는지
drag = {"t": None, "p0": None, "p1": None}


def pull(t, ip):
    """Pi의 MJPEG 미리보기를 계속 받아 frames[t]에 넣는다."""
    while True:
        try:
            with urllib.request.urlopen(f"http://{ip}:{PORT}/", timeout=5) as r:
                buf = b""
                while True:
                    buf += r.read(4096)
                    a = buf.find(b"\xff\xd8"); b = buf.find(b"\xff\xd9", a + 2)
                    if a >= 0 and b >= 0:
                        img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            frames[t] = img
                        buf = buf[b + 2:]
        except Exception:
            time.sleep(0.5)


def poll_det(t, ip):
    """Pi의 /det 을 계속 읽어 최근 검출 결과와 최근 N_WIN 번의 사람 유무를 기록한다."""
    hist[t] = collections.deque(maxlen=N_WIN)
    last = None
    while True:
        try:
            with urllib.request.urlopen(f"http://{ip}:{PORT}/det", timeout=3) as r:
                d = json.loads(r.read())
            dets[t] = d
            if d.get("t") is not None and d.get("n") != last:
                last = d.get("n")
                hist[t].append(bool(d.get("boxes")))
        except Exception:
            time.sleep(0.5)
        time.sleep(0.1)


def compose(targets, shots, flash, use_det):
    tiles = []
    for t in targets:
        f = frames.get(t)
        f = np.zeros((TILE_H, TILE_W, 3), np.uint8) if f is None else cv2.resize(f, (TILE_W, TILE_H))
        f = f.copy()
        d = dets.get(t) if use_det else None
        if d and d.get("crop"):
            x1, y1, x2, y2 = [int(v * SC) for v in d["crop"]]
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 220, 255), 2)
            for b in d.get("boxes", []):
                bx1, by1, bx2, by2 = [int(v * SC) for v in b[:4]]
                cv2.rectangle(f, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                cv2.putText(f, f"{b[4]:.2f}", (bx1 + 3, max(by1 + 16, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            h = list(hist.get(t, []))
            k = sum(h)
            on = k >= K_ON
            label = f"{'PERSON' if on else 'EMPTY'}  {k}/{len(h)}"
            cv2.rectangle(f, (TILE_W - 190, 0), (TILE_W, 34), (0, 0, 200) if on else (0, 130, 0), -1)
            cv2.putText(f, label, (TILE_W - 182, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            ms = d.get("ms")
            cv2.putText(f, f"{ms:.0f} ms" if ms else "", (10, TILE_H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
        if drag["t"] == t and drag["p0"] and drag["p1"]:
            i = targets.index(t)
            (ax, ay), (bx, by) = drag["p0"], drag["p1"]
            cv2.rectangle(f, (ax - i * TILE_W, ay), (bx - i * TILE_W, by), (255, 0, 255), 2)
        cv2.putText(f, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        if time.monotonic() < flash:
            cv2.rectangle(f, (0, 0), (TILE_W - 1, TILE_H - 1), (255, 255, 255), 12)
        tiles.append(f)
    img = np.hstack(tiles)
    help_ = "SPACE=photo  s=screen  drag=crop  r=reset  q=quit" if use_det else "SPACE=photo  q/Esc=quit"
    cv2.putText(img, f"{help_}   shots: {shots}", (10, TILE_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return img


def tile_to_main(targets, p0, p1):
    """미리보기 창에서 끈 사각형 → (대상, 사진 좌표 x1,y1,x2,y2)"""
    i = min(p0[0], p1[0]) // TILE_W
    if i >= len(targets) or max(p0[0], p1[0]) // TILE_W != i:
        return None, None
    xs = sorted([p0[0] - i * TILE_W, p1[0] - i * TILE_W]); ys = sorted([p0[1], p1[1]])
    if xs[1] - xs[0] < 10 or ys[1] - ys[0] < 5:
        return None, None
    box = [round(xs[0] / SC), round(ys[0] / SC), round(xs[1] / SC), round(ys[1] / SC)]
    box = [min(max(box[0], 0), MAIN_W), min(max(box[1], 0), MAIN_H), min(max(box[2], 0), MAIN_W), min(max(box[3], 0), MAIN_H)]
    return targets[i], box


def load_crops():
    try:
        return json.loads(CROP_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", default=os.environ.get("CAP_S", ""))
    ap.add_argument("targets", nargs="?", default=os.environ.get("CAP_T", "") or " ".join(IP))
    ap.add_argument("--no-video", action="store_true", default=os.environ.get("CAP_V", "y").strip().lower() == "n")
    ap.add_argument("--tag", default=os.environ.get("CAP_TAG", ""))
    env = lambda k, d: (os.environ.get(k) or "").strip() or d

    def num(k, d, what):
        """입력값을 숫자로. 비우거나 auto/default 면 기본값. 숫자가 아니면 알려 주고 끝냄"""
        v = env(k, "").lower().replace("us", "").replace("fps", "").strip()
        if v in ("", "auto", "a", "default", "d"):
            return d
        try:
            return float(v)
        except ValueError:
            sys.exit(f"{what} 값이 숫자가 아님: {os.environ.get(k)!r} (숫자를 넣거나, 자동이면 Enter)")
    ap.add_argument("--fps", type=float, default=num("CAP_FPS", 30, "FPS"))
    ap.add_argument("--exposure-us", type=int, default=int(num("CAP_EXP", 0, "Exposure")), help="0 = 자동")
    ap.add_argument("--gain", type=float, default=num("CAP_GAIN", 0, "Gain"), help="0 = 자동")
    ap.add_argument("--awb", default=env("CAP_AWB", "auto"), help="auto | lock | 빨강,파랑 (예 1.6,1.9)")
    ap.add_argument("--model", default=env("CAP_MODEL", ""), help="Pi의 ~/models/ 안 ONNX 파일 이름. 비우면 검출 안 함")
    ap.add_argument("--conf", type=float, default=num("CAP_CONF", 0.45, "Detection score"), help="사람으로 볼 최소 점수")
    a = ap.parse_args()
    if a.model.strip().lower() in ("none", "no", "n", "-"):
        a.model = ""
    a.model = re.sub(r"[^\w.-]", "", Path(a.model.strip().strip('"')).name)
    a.awb = re.sub(r"[^\w.,]", "", a.awb) or "auto"
    # 입력 정리: 세션은 영문·숫자·_-. 만, 대상은 대소문자·쉼표 허용 (예: "b, rgb")
    a.session = re.sub(r"[^\w.-]", "", a.session) or time.strftime("%m%d_%H%M")
    targets = [t for t in re.split(r"[\s,]+", a.targets.upper()) if t]
    if not targets or targets == ["ALL"]:
        targets = list(IP)
    bad = [t for t in targets if t not in IP]
    if bad or not targets:
        sys.exit(f"대상 이름이 잘못됨: {bad or a.targets!r} (pis.txt 에 있는 {' '.join(IP)} 중에서)")
    print(f"세션 {a.session}, 대상 {' '.join(targets)}, 영상 {'없음' if a.no_video else '녹화'}")
    print(f"노출: {a.fps:g}fps, 노출 {a.exposure_us or '자동'}{'us' if a.exposure_us else ''}, "
          f"게인 {a.gain or '자동'}, 화이트밸런스 {a.awb}")
    crops = load_crops()
    if a.model:
        print(f"검출: ~/models/{a.model}, 점수 {a.conf}, 영역 " + ", ".join(f"{t}={crops.get(t, 'full')}" for t in targets))
    out = Path(os.environ.get("CAP_ROOT") or HERE.parent.parent / "dataset") / a.session
    out.mkdir(parents=True, exist_ok=True)

    print("== 준비")
    for t in targets:
        h = IP[t]
        r = run(SSH + [f"linux@{h}", "pgrep -fc '[p]ython.*(psafe|node_rec|capture.py)'; true"])
        if r.returncode != 0:
            sys.exit(f"  {t}({h}) 접속 실패 -> 중단")
        if r.stdout.strip() != "0":
            sys.exit(f"  {t} 카메라 사용 중(노드 실행 중) -> 먼저 끄세요 (시연 종료.bat)")
        run(["scp", "-q", "-o", "BatchMode=yes", str(HERE / "capture.py"), str(HERE / "detect.py"), f"linux@{h}:"])
        if a.model:
            r = run(SSH + [f"linux@{h}", f"{PY} -c 'import onnxruntime, cv2' && test -f ~/models/{a.model} && echo OK"])
            if "OK" not in r.stdout:
                sys.exit(f"  {t}: 검출 준비 안 됨 (~/models/{a.model} 이 없거나 onnxruntime·opencv 미설치) -> '4_model_setup.bat' 먼저 실행\n"
                         f"  {r.stdout.strip()} {r.stderr.strip()[-300:]}")

    tag = a.tag.replace("'", "")
    extra = " --no-video" if a.no_video else ""
    extra += f" --fps {a.fps:g} --exposure-us {a.exposure_us} --gain {a.gain:g} --awb {a.awb}"
    procs = {}
    for t in targets:
        det = f" --model ~/models/{a.model} --conf {a.conf:g} --crop {crops.get(t, 'full')}" if a.model else ""
        cmd = f"{PY} -u capture.py --session '{a.session}' --manual{extra}{det} --preview-port {PORT} --tag '{tag}'"
        p = subprocess.Popen(SSH + [f"linux@{IP[t]}", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        procs[t] = p
        threading.Thread(target=lambda t=t, p=p: [print(f"  {t}: {l.rstrip()}", flush=True) for l in p.stdout],
                         daemon=True).start()

    for t in targets:
        threading.Thread(target=pull, args=(t, IP[t]), daemon=True).start()
        if a.model:
            threading.Thread(target=poll_det, args=(t, IP[t]), daemon=True).start()

    def send(t, line):
        try:
            procs[t].stdin.write(line + "\n"); procs[t].stdin.flush()
        except OSError:
            pass

    win = "ExitGuard capture"
    cv2.namedWindow(win)
    if a.model:
        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN:
                drag.update(t=targets[min(x // TILE_W, len(targets) - 1)], p0=(x, y), p1=(x, y))
            elif ev == cv2.EVENT_MOUSEMOVE and drag["p0"]:
                drag["p1"] = (x, y)
            elif ev == cv2.EVENT_LBUTTONUP and drag["p0"]:
                t, box = tile_to_main(targets, drag["p0"], (x, y))
                drag.update(t=None, p0=None, p1=None)
                if t:
                    crops[t] = ",".join(map(str, box))
                    CROP_FILE.write_text(json.dumps(crops, indent=1), encoding="utf-8")
                    send(t, f"c {crops[t]}")
                    print(f"-- {t} 검출 영역 {crops[t]} (crop.json 저장)", flush=True)
        cv2.setMouseCallback(win, on_mouse)

    screens = out / "screens"
    def save_screen(img, why):
        screens.mkdir(exist_ok=True)
        f = screens / f"{time.strftime('%H%M%S')}_{why}.jpg"
        cv2.imwrite(str(f), img)
        return f

    print("== 카메라 켜는 중... '준비됨'이 뜨면  [스페이스]=사진   [q/Esc]=끝"
          + ("   [마우스 끌기]=검출 영역  [s]=화면 저장  [r]=영역 초기화" if a.model else ""), flush=True)
    shots, flash = 0, 0.0
    while True:
        if any(p.poll() is not None for p in procs.values()):
            print("  !! Pi 쪽 프로그램이 끝남 -> 종료")
            break
        img = compose(targets, shots, flash, bool(a.model))
        cv2.imshow(win, img)
        wk = cv2.waitKey(30) & 0xFF  # 미리보기 창에서 누른 키
        k = chr(wk) if wk != 255 else (msvcrt.getwch() if msvcrt.kbhit() else "")
        if not k:
            continue
        if k == " ":
            flash = time.monotonic() + 0.25
            shots += 1
            for t in targets:
                send(t, "p")
            if a.model:
                save_screen(img, f"{shots:04d}")
            print(f"-- 찰칵 #{shots}", flush=True)
        elif k.lower() == "s" and a.model:
            print(f"-- 화면 저장: {save_screen(img, 'screen')}", flush=True)
        elif k.lower() == "r" and a.model:
            for t in targets:
                crops.pop(t, None); send(t, "c full")
            CROP_FILE.write_text(json.dumps(crops, indent=1), encoding="utf-8")
            print("-- 검출 영역 초기화 (가운데 띠)", flush=True)
        elif k.lower() == "q" or k == "\x1b":
            break
    cv2.destroyAllWindows()

    time.sleep(0.5)  # 마지막 사진 요청이 처리될 시간
    for p in procs.values():
        try:
            p.stdin.write("q\n"); p.stdin.flush(); p.stdin.close()
        except OSError:
            pass
    for p in procs.values():
        p.wait(timeout=60)
    time.sleep(0.3)

    print("== 가져오기")
    for t in targets:
        r = run(["scp", "-q", "-r", "-o", "BatchMode=yes", f"linux@{IP[t]}:dataset/{a.session}/*", str(out) + "/"])
        if r.returncode != 0:
            print(f"  {t} 가져오기 실패 (Pi의 ~/dataset/{a.session} 확인)")
    print(f"== 모은 곳: {out}")
    for d in sorted(x for x in out.iterdir() if x.is_dir()):
        if d.name == "screens":
            print(f"  screens: 미리보기 화면 {len(list(d.glob('*.jpg')))}장")
            continue
        print(f"  {d.name}: 영상 {len(list(d.glob('video_*')))}개, 사진 {len(list((d / 'photos').glob('*.jpg')))}장"
              + (f", 검출 기록 {len(list(d.glob('det_*.csv')))}개" if a.model else ""))


if __name__ == "__main__":
    main()