from pathlib import Path
from ultralytics import YOLO

folder = Path(__file__).resolve().parent
model = YOLO(str(folder / "best_640_320.pt"))

model.export(
    format="onnx",
    imgsz=(320, 640),  # 높이, 너비
    batch=1,
    device="cpu",
    half=False,       # FP32
    dynamic=False,
    simplify=False,
    opset=12,
    nms=False,
)