#!/usr/bin/env python3
"""Pi에 검출 모델 넣기 (Windows PC에서, 처음 한 번 + 모델을 바꿀 때마다).

    python setup_model.py <모델.onnx> [대상 "A B" (비우면 pis.txt 전부)]

하는 일 (Pi마다)
1. ONNX 파일을 ~/models/ 로 복사
2. 처음이면 가상환경 ~/eg 를 만들고 onnxruntime, opencv 설치 (Pi가 인터넷에 연결되어 있어야 함)
   --system-site-packages 로 만들어 카메라 라이브러리(picamera2)는 시스템 것을 그대로 씀
3. detect.py 로 모델을 열어 보고 추론 시간을 잰다

지하주차장(인터넷 없음)에 가기 전에, 인터넷 되는 곳에서 미리 실행할 것.
"""
import argparse, os, re, subprocess, sys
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
# numpy 2 를 따로 깔면 시스템 picamera2 가 깨질 수 있어 1.x 로 고정. opencv 4.12 부터는 numpy 2 가 필요해 그 아래로
PKGS = "onnxruntime 'opencv-python-headless<4.12' 'numpy<2'"


def run(cmd, show=False):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if show and (r.stdout.strip() or r.stderr.strip()):
        print("    " + (r.stdout + r.stderr).strip().replace("\n", "\n    ")[-1500:])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=os.environ.get("CAP_MODEL_PATH", ""))
    ap.add_argument("targets", nargs="?", default=os.environ.get("CAP_T", "") or " ".join(IP))
    a = ap.parse_args()
    model = Path(a.model.strip().strip('"'))
    if not model.is_file() or model.suffix.lower() != ".onnx":
        sys.exit(f"ONNX 파일을 찾을 수 없음: {model}")
    name = re.sub(r"[^\w.-]", "_", model.name)
    targets = [t for t in re.split(r"[\s,]+", a.targets.upper()) if t]
    bad = [t for t in targets if t not in IP]
    if bad or not targets:
        sys.exit(f"대상 이름이 잘못됨: {bad or a.targets!r} (pis.txt 에 있는 {' '.join(IP)} 중에서)")
    print(f"모델 {model.name} -> Pi의 ~/models/{name}, 대상 {' '.join(targets)}\n")

    ok = []
    for t in targets:
        h = IP[t]
        print(f"== {t} ({h})")
        r = run(SSH + [f"linux@{h}", "uname -m; mkdir -p ~/models"])
        if r.returncode != 0:
            print("    접속 실패 (와이파이·전원 확인, 1_setup.bat)"); continue
        arch = r.stdout.split()[0] if r.stdout.split() else "?"
        if arch != "aarch64":
            print(f"    !! 이 Pi는 {arch} (64비트 Arm 아님) -> onnxruntime 설치가 안 될 수 있음. 64비트 Raspberry Pi OS 권장")
        if run(["scp", "-q", "-o", "BatchMode=yes", str(model), f"linux@{h}:models/{name}"]).returncode != 0 or \
           run(["scp", "-q", "-o", "BatchMode=yes", str(HERE / "detect.py"), str(HERE / "capture.py"), f"linux@{h}:"]).returncode != 0:
            print("    파일 복사 실패"); continue
        print("    모델·코드 복사 완료")
        r = run(SSH + [f"linux@{h}", "~/eg/bin/python3 -c 'import onnxruntime, cv2, picamera2' 2>/dev/null && echo READY"])
        if "READY" not in r.stdout:
            print("    가상환경 ~/eg 만들고 onnxruntime·opencv 설치 중 (몇 분 걸릴 수 있음, Pi 인터넷 필요)...", flush=True)
            r = run(SSH + [f"linux@{h}", "set -e; [ -x ~/eg/bin/python3 ] || python3 -m venv --system-site-packages ~/eg; "
                                         f"~/eg/bin/pip install -q --disable-pip-version-check {PKGS}; "
                                         "~/eg/bin/python3 -c 'import onnxruntime, cv2, picamera2' && echo READY"], show=True)
            if "READY" not in r.stdout:
                print("    !! 설치 실패. Pi가 인터넷에 연결되어 있는지 확인하고 다시 실행"); continue
        test = ("import sys, time, numpy as np; sys.path.insert(0, '.'); from detect import Detector, fit_aspect; "
                f"d = Detector('models/{name}'); img = np.zeros((960, 1280, 3), np.uint8); c = fit_aspect([0, 0, 1280, 960], d.aspect, 1280, 960); "
                "d(img, c); ms = [d(img, c)[1] for _ in range(5)]; "
                "print(f'OK 입력 {d.w}x{d.h}, 추론 {sum(ms) / len(ms):.0f} ms (약 {1000 / (sum(ms) / len(ms)):.1f} fps)')")
        r = run(SSH + [f"linux@{h}", f"cd ~ && ~/eg/bin/python3 -c \"{test}\""])
        if r.stdout.startswith("OK"):
            print("    " + r.stdout.strip()); ok.append(t)
        else:
            print("    !! 모델을 열지 못함:"); print("    " + (r.stdout + r.stderr).strip()[-800:])
    print(f"\n완료: {' '.join(ok) or '없음'}" + (f"   실패: {' '.join(t for t in targets if t not in ok)}" if len(ok) < len(targets) else ""))
    if ok:
        print(f"이제 2_manual_capture.bat 에서 모델 이름에 {name} 을 입력하면 실시간 검출이 켜집니다.")


if __name__ == "__main__":
    main()
