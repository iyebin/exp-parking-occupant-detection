"""Evaluate every ONNX model against YOLO-format test images on CPU."""
import csv
import gc
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import onnx
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "yolo_v2"  # Change this to your dataset root.
DATASET_SPLIT = "test"
MODEL_DIR = BASE_DIR / "onnx_models"
PERSON_CLASS_ID = 0
CONFIDENCE = 0.1
MATCH_IOU = 0.5
NMS_IOU = 0.7
WARM = 10
# Used only when model height/width are dynamic. Order is (height, width).
DYNAMIC_IMGSZ = (640, 640)

def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



def load_dataset():
    image_root = DATASET_PATH / "images" / DATASET_SPLIT
    label_root = DATASET_PATH / "labels" / DATASET_SPLIT
    paths = sorted(p for p in image_root.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        raise ValueError(f"No images under {image_root}")
    dataset = []
    for image_path in paths:
        label_path = label_root / image_path.relative_to(image_root).with_suffix(".txt")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label: {label_path}; use empty files for negatives")
        labels = []
        for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            values = np.asarray([float(v) for v in line.split()])
            if (len(values) != 5 or not np.isfinite(values).all()
                    or values[0] < 0 or values[0] != int(values[0])
                    or np.any(values[1:] < 0) or np.any(values[1:] > 1)
                    or np.any(values[3:] <= 0)):
                raise ValueError(f"Invalid YOLO detection label: {label_path}:{line_number}")
            if int(values[0]) == PERSON_CLASS_ID:
                labels.append(values[1:])
        dataset.append((image_path, np.asarray(labels).reshape(-1, 4)))
    return dataset


def match_boxes(predictions, targets):
    # Confidence-ordered, one-to-one matching, IoU >= MATCH_IOU.
    matched = np.zeros(len(targets), dtype=bool)
    true_positives = 0
    for box in predictions:
        left_top = np.maximum(box[:2], targets[:, :2])
        right_bottom = np.minimum(box[2:], targets[:, 2:])
        intersection = np.prod(np.maximum(right_bottom - left_top, 0), axis=1)
        area_pred = np.prod(np.maximum(box[2:] - box[:2], 0))
        area_target = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
        overlaps = intersection / np.maximum(area_pred + area_target - intersection, 1e-9)
        overlaps[matched] = -1
        if len(overlaps) and overlaps.max() >= MATCH_IOU:
            matched[overlaps.argmax()] = True
            true_positives += 1
    return true_positives, len(predictions) - true_positives, len(targets) - true_positives


def ratio(numerator, denominator):
    # Undefined values are blank in CSV.
    return numerator / denominator if denominator else ""


def evaluate_dataset(model, dataset, res, output_path):
    kwargs = dict(imgsz=res, rect=False, device="cpu", classes=[0],
                  conf=CONFIDENCE, iou=NMS_IOU, verbose=False)
    first = cv2.imread(str(dataset[0][0]))
    if first is None:
        raise ValueError(f"Cannot decode {dataset[0][0]}")
    for _ in range(WARM):
        model.predict(first, **kwargs)
    rows = []
    tp = fp = fn = 0
    occupied_tp = occupied_fp = occupied_fn = empty_correct = 0
    for image_path, normalized in dataset:
        start = time.perf_counter()
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Cannot decode {image_path}")
        height, width = frame.shape[:2]
        predict_start = time.perf_counter()
        result = model.predict(frame, **kwargs)[0]
        end = time.perf_counter()
        centers = normalized[:, :2] * [width, height]
        half_sizes = normalized[:, 2:] * [width, height] / 2
        targets = np.concatenate([centers - half_sizes, centers + half_sizes], axis=1)
        boxes = result.boxes.xyxy.cpu().numpy()
        confidence = result.boxes.conf.cpu().numpy()
        boxes = boxes[np.argsort(-confidence, kind="stable")]
        image_tp, image_fp, image_fn = match_boxes(boxes, targets)
        tp += image_tp
        fp += image_fp
        fn += image_fn
        actual, predicted = len(targets) > 0, len(boxes) > 0
        occupied_tp += int(actual and predicted)
        occupied_fp += int(not actual and predicted)
        occupied_fn += int(actual and not predicted)
        empty_correct += int(not actual and not predicted)
        rows.append(dict(image=str(image_path), gt_people=len(targets),
                         predicted_people=len(boxes), tp=image_tp, fp=image_fp, fn=image_fn,
                         inference_ms=result.speed["inference"],
                         processing_ms=(end - predict_start) * 1000,
                         image_read_and_predict_ms=(end - start) * 1000))
    save_csv(output_path, rows)
    inference = np.asarray([r["inference_ms"] for r in rows])
    process = np.asarray([r["processing_ms"] for r in rows])
    elapsed = sum(r["image_read_and_predict_ms"] for r in rows) / 1000
    return dict(
        test_images=len(rows), confidence=CONFIDENCE, match_iou=MATCH_IOU,
        tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
        f1=ratio(2*tp, 2*tp+fp+fn),
        occupancy_precision=ratio(occupied_tp, occupied_tp+occupied_fp),
        occupancy_recall=ratio(occupied_tp, occupied_tp+occupied_fn),
        empty_false_alarm_rate=ratio(occupied_fp, occupied_fp+empty_correct),
        dataset_inference_mean_ms=float(inference.mean()),
        dataset_inference_p50_ms=float(np.percentile(inference, 50)),
        dataset_inference_p95_ms=float(np.percentile(inference, 95)),
        dataset_inference_fps=1000/float(inference.mean()),
        dataset_processing_mean_ms=float(process.mean()),
        dataset_processing_fps=1000/float(process.mean()),
        dataset_read_predict_fps=len(rows)/elapsed,
    )



def model_input_size(path):
    graph = onnx.load(str(path), load_external_data=False)
    initializers = {item.name for item in graph.graph.initializer}
    inputs = [item for item in graph.graph.input if item.name not in initializers]
    if len(inputs) != 1:
        raise ValueError("Expected one image input")
    dims = inputs[0].type.tensor_type.shape.dim
    if len(dims) != 4:
        raise ValueError("Expected NCHW image input")
    if dims[0].dim_value not in (0, 1) or dims[1].dim_value not in (0, 3):
        raise ValueError("Only batch 1, 3-channel NCHW input is supported")
    height = dims[2].dim_value or DYNAMIC_IMGSZ[0]
    width = dims[3].dim_value or DYNAMIC_IMGSZ[1]
    return (height, width), not (dims[2].dim_value and dims[3].dim_value)


def main():
    paths = sorted(p for p in MODEL_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() == ".onnx")
    if not paths:
        raise FileNotFoundError(f"No ONNX models in {MODEL_DIR}")
    dataset = load_dataset()
    out = BASE_DIR / "results" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    summaries, errors = [], []
    print(f"Images: {len(dataset)}, models: {len(paths)}", flush=True)
    for index, path in enumerate(paths, 1):
        model = None
        try:
            size, dynamic = model_input_size(path)
            height, width = size
            print(f"[{index}/{len(paths)}] {path.name}: {width}x{height}", flush=True)
            model = YOLO(str(path), task="detect")
            metrics = evaluate_dataset(model, dataset, size,
                                       out / f"{path.stem}_images.csv")
            summaries.append(dict(
                model_file=path.name, width=width, height=height,
                dynamic_input=dynamic, device="cpu",
                size_MB=path.stat().st_size / 1e6, **metrics))
            save_csv(out / "summary.csv", summaries)
        except Exception as error:
            errors.append(dict(model_file=path.name, error=str(error)))
            save_csv(out / "errors.csv", errors)
            traceback.print_exc()
        finally:
            del model
            gc.collect()
    print(f"Completed: {len(summaries)}, failed: {len(errors)}")
    print(f"Saved: {out}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
