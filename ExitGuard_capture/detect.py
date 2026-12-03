#!/usr/bin/env python3
"""ExitGuard 실시간 사람 검출 (Pi에서 capture.py 가 불러 씀).

카메라 화면(1280x960)에서 자르기 영역(crop)을 잘라 → 모델 입력 크기(예 640x192)로 맞추고(letterbox)
→ ONNX 모델 실행 → 사람(0번) 박스만 원래 화면 좌표로 돌려준다.

지원하는 ONNX 출력
- 일반: [1, 4+클래스수, N] (cx, cy, w, h, 클래스 점수...) → 여기서 NMS
- e2e : [1, 300, 6] (x1, y1, x2, y2, 점수, 클래스) → NMS 필요 없음

따로 시험:  python3 detect.py 모델.onnx 사진.jpg [x1,y1,x2,y2]
"""
import time

import numpy as np


def fit_aspect(box, aspect, W, H):
    """자르기 영역을 모델 입력 비율(가로/세로)에 맞게 넓힌다. 중심은 유지, 화면 밖으로 나가면 안쪽으로 민다."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(x2 - x1, 8), max(y2 - y1, 8)
    if w / h < aspect: w = h * aspect
    else: h = w / aspect
    w, h = min(w, W), min(h, H)
    if w / h > aspect + 1e-6: w = h * aspect          # 화면 크기에 막혔으면 다른 변을 줄임
    else: h = min(h, w / aspect)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = min(max(cx - w / 2, 0), W - w); y1 = min(max(cy - h / 2, 0), H - h)
    return [int(round(x1)), int(round(y1)), int(round(x1 + w)), int(round(y1 + h))]


def nms(b, s, iou):
    if not len(b): return []
    x1, y1, x2, y2 = b.T; area = (x2 - x1) * (y2 - y1); order = s.argsort()[::-1]; keep = []
    while len(order):
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < iou]
    return keep


class Detector:
    def __init__(self, path, conf=0.45, iou=0.5, threads=3):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        _, _, self.h, self.w = self.inp.shape                     # 정적 ONNX: [1, 3, 높이, 너비]
        if not (isinstance(self.h, int) and isinstance(self.w, int)):
            raise ValueError(f"입력 크기가 고정된(static) ONNX 가 필요함: {self.inp.shape}")
        self.aspect = self.w / self.h
        self.conf, self.iou = conf, iou

    def letterbox(self, img):
        import cv2
        ih, iw = img.shape[:2]; r = min(self.h / ih, self.w / iw)
        nh, nw = round(ih * r), round(iw * r)
        out = np.full((self.h, self.w, 3), 114, np.uint8)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return out, r, left, top

    def __call__(self, bgr, crop):
        """bgr: 카메라 화면 (picamera2 'RGB888' 은 메모리상 BGR 순서). crop: [x1,y1,x2,y2] 화면 픽셀.
        반환: ([[x1,y1,x2,y2,점수], ...] 화면 좌표, 추론 ms)"""
        x1, y1, x2, y2 = crop
        lb, r, left, top = self.letterbox(bgr[y1:y2, x1:x2])
        x = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0   # BGR→RGB
        t = time.perf_counter()
        out = self.sess.run(None, {self.inp.name: x})[0]
        ms = (time.perf_counter() - t) * 1000
        if out.ndim == 3 and out.shape[2] == 6:                 # e2e: [1, 300, 6]
            p = out[0]; p = p[(p[:, 5] == 0) & (p[:, 4] >= self.conf)]
            b, s = p[:, :4].copy(), p[:, 4]
        else:                                                   # 일반: [1, 4+C, N]
            p = out[0]; s = p[4]; m = s >= self.conf
            cx, cy, bw, bh = p[:4, m]; s = s[m]
            b = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            k = nms(b, s, self.iou); b, s = b[k], s[k]
        b[:, [0, 2]] = (b[:, [0, 2]] - left) / r + x1
        b[:, [1, 3]] = (b[:, [1, 3]] - top) / r + y1
        b[:, [0, 2]] = b[:, [0, 2]].clip(x1, x2); b[:, [1, 3]] = b[:, [1, 3]].clip(y1, y2)
        o = s.argsort()[::-1]
        return [[round(float(v), 1) for v in bb] + [round(float(sc), 3)] for bb, sc in zip(b[o], s[o])], ms


if __name__ == "__main__":
    import sys
    import cv2
    det = Detector(sys.argv[1])
    img = cv2.imread(sys.argv[2]); H, W = img.shape[:2]
    crop = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 0, W, H]
    crop = fit_aspect(crop, det.aspect, W, H)
    det(img, crop)                                              # 첫 실행은 느림 (준비)
    boxes, ms = det(img, crop)
    print(f"입력 {det.w}x{det.h}, 자르기 {crop}, {ms:.0f} ms")
    for b in boxes: print("  사람", b)
