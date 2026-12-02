#!/usr/bin/env python3
"""수동 촬영 (Windows PC에서): 스페이스바 = 선택한 Pi 전부에서 사진 1장 동시에, q/Esc = 끝내고 PC로 가져오기.

    python manual.py <세션> [대상 "A B RGB"] [--no-video] [--tag "메모"]

영상은 시작부터 q까지 계속 녹화된다(--no-video면 사진만). 모은 곳: ai_pj1/dataset/<세션>/<호스트>/
"""
import argparse, msvcrt, os, re, subprocess, sys, threading, time, urllib.request

import cv2
import numpy as np
from pathlib import Path

IP = {"A": "192.168.20.22", "B": "192.168.20.10", "RGB": "192.168.20.30"}
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new"]
HERE = Path(__file__).resolve().parent
PORT = 8090
frames = {}  # 대상 -> 최근 미리보기 (BGR)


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


def show(targets, shots, flash):
    tiles = []
    for t in targets:
        f = frames.get(t)
        f = np.zeros((360, 480, 3), np.uint8) if f is None else cv2.resize(f, (480, 360))
        f = f.copy()
        cv2.putText(f, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        if time.monotonic() < flash:
            cv2.rectangle(f, (0, 0), (479, 359), (255, 255, 255), 12)
        tiles.append(f)
    img = np.hstack(tiles)
    cv2.putText(img, f"SPACE=photo  q/Esc=quit   shots: {shots}", (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("ExitGuard capture", img)
    return cv2.waitKey(30) & 0xFF


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", default=os.environ.get("CAP_S", ""))
    ap.add_argument("targets", nargs="?", default=os.environ.get("CAP_T", "") or "A B RGB")
    ap.add_argument("--no-video", action="store_true", default=os.environ.get("CAP_V", "y").strip().lower() == "n")
    ap.add_argument("--tag", default=os.environ.get("CAP_TAG", ""))
    a = ap.parse_args()
    # 입력 정리: 세션은 영문·숫자·_-. 만, 대상은 대소문자·쉼표 허용 (예: "b, rgb")
    a.session = re.sub(r"[^\w.-]", "", a.session) or time.strftime("%m%d_%H%M")
    targets = [t for t in re.split(r"[\s,]+", a.targets.upper()) if t]
    bad = [t for t in targets if t not in IP]
    if bad or not targets:
        sys.exit(f"대상 이름이 잘못됨: {bad or a.targets!r} (A B RGB 중에서)")
    print(f"세션 {a.session}, 대상 {' '.join(targets)}, 영상 {'없음' if a.no_video else '녹화'}")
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
        run(["scp", "-q", "-o", "BatchMode=yes", str(HERE / "capture.py"), f"linux@{h}:capture.py"])

    tag = a.tag.replace("'", "")
    extra = " --no-video" if a.no_video else ""
    procs = {}
    for t in targets:
        cmd = f"python3 -u capture.py --session '{a.session}' --manual{extra} --preview-port {PORT} --tag '{tag}'"
        p = subprocess.Popen(SSH + [f"linux@{IP[t]}", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        procs[t] = p
        threading.Thread(target=lambda t=t, p=p: [print(f"  {t}: {l.rstrip()}", flush=True) for l in p.stdout],
                         daemon=True).start()

    for t in targets:
        threading.Thread(target=pull, args=(t, IP[t]), daemon=True).start()
    print("== 카메라 켜는 중... '준비됨'이 뜨면  [스페이스]=사진   [q/Esc]=끝", flush=True)
    shots, flash = 0, 0.0
    while True:
        if any(p.poll() is not None for p in procs.values()):
            print("  !! Pi 쪽 프로그램이 끝남 -> 종료")
            break
        wk = show(targets, shots, flash)  # 미리보기 창에서 누른 키
        k = chr(wk) if wk != 255 else (msvcrt.getwch() if msvcrt.kbhit() else "")
        if not k:
            continue
        if k == " ":
            flash = time.monotonic() + 0.25
            shots += 1
            for p in procs.values():
                try:
                    p.stdin.write("p\n"); p.stdin.flush()
                except OSError:
                    pass
            print(f"-- 찰칵 #{shots}", flush=True)
        elif k.lower() == "q" or k == "\x1b":
            break
    cv2.destroyAllWindows()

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
        print(f"  {d.name}: 영상 {len(list(d.glob('video_*')))}개, 사진 {len(list((d / 'photos').glob('*.jpg')))}장")


if __name__ == "__main__":
    main()
