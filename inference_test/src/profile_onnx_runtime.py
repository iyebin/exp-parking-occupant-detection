"""Profile live Pi camera frames using ONNX Runtime and YOLO postprocessing.
Run: python profile_onnx_runtime.py --duration 60
Models: onnx_models/model_640.onnx or model_(160, 512).onnx (height, width).
"""
import argparse
import csv
import json
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def input_size_from_name(path):
    match = re.fullmatch(
        r".+_(?:(?P<square>[0-9]+)|\(\s*(?P<height>[0-9]+)\s*,\s*(?P<width>[0-9]+)\s*\))",
        path.stem,
    )
    if match is None:
        raise ValueError(f"Cannot read input shape from {path.name}; expected model_640.onnx or model_(160, 512).onnx (height, width)")
    h = int(match['square'] or match['height'])
    w = int(match['square'] or match['width'])
    if h <= 0 or w <= 0:
        raise ValueError(f"Input dimensions must be positive: {path.name}")
    return h, w


def discover_models(model_dir):
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model folder does not exist: {model_dir}")
    paths = sorted(p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() == '.onnx')
    if not paths:
        raise FileNotFoundError(f"No ONNX models in {model_dir}")
    return [(p.stem, input_size_from_name(p), p) for p in paths]


def save_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_frame(np, cv2, frame, size, dtype):
    """Match Ultralytics' numpy-image path: letterbox, BGR->RGB, CHW, /255."""
    h, w = size
    ih, iw = frame.shape[:2]
    scale = min(h / ih, w / iw)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    image = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = w - nw, h - nh
    image = cv2.copyMakeBorder(image, round(dh / 2 - 0.1), round(dh / 2 + 0.1),
                               round(dw / 2 - 0.1), round(dw / 2 + 0.1),
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=dtype) / dtype(255)


def summarize_trace(trace_path, output_dir, warmup, runs):
    with trace_path.open(encoding='utf-8') as f:
        trace = json.load(f)
    events = trace if isinstance(trace, list) else trace.get('traceEvents', [])
    # model_run spans identify the runs to retain and exclude warmup nodes.
    model_runs = sorted((e for e in events if e.get('name') == 'model_run' and e.get('ph') == 'X'), key=lambda e: e.get('ts', 0))
    selected = model_runs[warmup:warmup + runs]
    if len(selected) != runs:
        print('  Warning: could not identify measured model_run events; operator CSVs are empty.')
    intervals = [(e['ts'], e['ts'] + e['dur']) for e in selected]
    groups = defaultdict(list)
    nodes = defaultdict(list)
    for e in events:
        if e.get('cat') != 'Node' or not e.get('name', '').endswith('_kernel_time') or e.get('ph') != 'X':
            continue
        ts = e.get('ts', -1)
        if not any(start <= ts <= end for start, end in intervals):
            continue
        a = e.get('args') or {}
        op, provider = a.get('op_name', 'unknown'), a.get('provider', 'unknown')
        duration = e.get('dur', 0) / 1000.0  # trace microseconds -> milliseconds
        groups[(op, provider)].append(duration)
        nodes[(e['name'], op, provider)].append(duration)
    total = sum(sum(v) for v in groups.values())
    def row(values):
        s = sum(values)
        return dict(calls=len(values), total_ms=round(s, 4), mean_ms=round(s / len(values), 4),
                    ms_per_run=round(s / runs, 4), share_pct=round(100 * s / total, 2) if total else 0)
    op_rows = [dict(operator=k[0], provider=k[1], **row(v)) for k, v in groups.items()]
    node_rows = [dict(node=k[0], operator=k[1], provider=k[2], **row(v)) for k, v in nodes.items()]
    for data in (op_rows, node_rows):
        data.sort(key=lambda x: x['total_ms'], reverse=True)
    common = ['calls', 'total_ms', 'mean_ms', 'ms_per_run', 'share_pct']
    save_csv(output_dir / 'operators.csv', op_rows, ['operator', 'provider'] + common)
    save_csv(output_dir / 'nodes.csv', node_rows, ['node', 'operator', 'provider'] + common)
    return op_rows


def profile_model(np, cv2, torch, ops, ort, camera, path, size, args, output_dir):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(output_dir / 'trace')
    if args.threads:
        options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f'Expected one image input; found {len(inputs)}')
    inp = inputs[0]
    dtype_map = {'tensor(float)': np.float32, 'tensor(float16)': np.float16}
    if inp.type not in dtype_map:
        raise ValueError(f'Unsupported input type {inp.type}; expected float32 or float16')
    expected = [1, 3, *size]
    if len(inp.shape) != 4 or any(isinstance(d, int) and d > 0 and d != want for d, want in zip(inp.shape, expected)):
        raise ValueError(f'Filename shape {expected} does not match model input {inp.shape}')
    samples = []
    def run_frame():
        start = time.perf_counter()
        frame = camera.capture_array()
        captured = time.perf_counter()
        tensor = prepare_frame(np, cv2, frame, size, dtype_map[inp.type])
        preprocessed = time.perf_counter()
        output = session.run(None, {inp.name: tensor})
        inferred = time.perf_counter()
        # Ultralytics handles standard YOLO and end-to-end [batch, detections, 6] outputs.
        pred = torch.from_numpy(output[0])
        boxes = ops.non_max_suppression(pred, conf_thres=0.1, iou_thres=0.7, classes=[0])[0]
        if len(boxes):
            ops.scale_boxes(tensor.shape[2:], boxes[:, :4], frame.shape[:2])
        end = time.perf_counter()
        return dict(capture_ms=(captured-start)*1000, preprocess_ms=(preprocessed-captured)*1000,
                    inference_ms=(inferred-preprocessed)*1000, postprocess_ms=(end-inferred)*1000,
                    total_ms=(end-start)*1000, people=len(boxes))
    try:
        for _ in range(args.warmup):
            run_frame()
        loop_start = time.perf_counter()
        while time.perf_counter() - loop_start < args.duration:
            samples.append(run_frame())
        elapsed = time.perf_counter() - loop_start
    finally:
        trace_path = Path(session.end_profiling())
    op_rows = summarize_trace(trace_path, output_dir, args.warmup, len(samples))
    save_csv(output_dir / 'frames.csv', [dict(frame=i, **row) for i, row in enumerate(samples, 1)],
             ['frame', 'capture_ms', 'preprocess_ms', 'inference_ms', 'postprocess_ms', 'total_ms', 'people'])
    result = dict(model=path.name, input_h=size[0], input_w=size[1], frames=len(samples),
                  elapsed_s=round(elapsed, 3), warmup=args.warmup, provider='CPUExecutionProvider',
                  intra_op_threads=args.threads or 'ORT default', ort_version=ort.__version__,
                  actual_fps=round(len(samples)/elapsed, 3), trace=str(trace_path))
    for key in ('capture_ms', 'preprocess_ms', 'inference_ms', 'postprocess_ms', 'total_ms'):
        values = [row[key] for row in samples]
        result[key.replace('_ms', '_mean_ms')] = round(statistics.mean(values), 3)
        result[key.replace('_ms', '_p95_ms')] = round(float(np.percentile(values, 95)), 3)
    print(f"  {len(samples)} frames / {elapsed:.2f}s = {result['actual_fps']:.2f} FPS")
    print(f"  capture={result['capture_mean_ms']:.1f} ms, preprocess={result['preprocess_mean_ms']:.1f} ms, inference={result['inference_mean_ms']:.1f} ms, postprocess={result['postprocess_mean_ms']:.1f} ms")
    for row in op_rows[:5]:
        print(f"  {row['operator']:20s} {row['ms_per_run']:9.3f} ms/run  {row['share_pct']:6.2f}%")
    return result


def main():
    parser = argparse.ArgumentParser(description='Profile live Picamera2 -> preprocessing -> ONNX Runtime -> YOLO postprocessing.')
    parser.add_argument('--model-dir', type=Path, default=Path('onnx_models'))
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--duration', type=float, default=60, help='Measurement seconds per model (default: 60)')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup frames, excluded from CSV (default: 10)')
    parser.add_argument('--threads', type=int, default=0, help='ORT intra-op threads; 0 uses ORT default')
    parser.add_argument('--hflip', action='store_true')
    parser.add_argument('--vflip', action='store_true')
    parser.add_argument('--cooldown', type=float, default=0, help='Seconds between models')
    parser.add_argument('--output-dir', type=Path, default=Path('profile_results'))
    args = parser.parse_args()
    if args.duration <= 0 or args.warmup < 0 or args.threads < 0 or args.cooldown < 0:
        parser.error('--duration must be positive; other numeric options must be non-negative')
    try:
        paths = discover_models(args.model_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f'Found {len(paths)} ONNX models in {args.model_dir}')
    for _, (h, w), path in paths:
        print(f'  {path.name}: (H,W)=({h}, {w}), W x H={w}x{h}')
    if args.list_models:
        return
    try:
        import numpy as np
        import cv2
        import torch
        import onnxruntime as ort
        from ultralytics.utils import ops
        from libcamera import Transform
        from picamera2 import Picamera2
    except ImportError as exc:
        parser.error(f'Missing dependency: {exc}. Run on Raspberry Pi with Picamera2, libcamera, numpy, opencv, torch, ultralytics and onnxruntime installed.')
    output = args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    rows, errors = [], []
    camera = Picamera2()
    try:
        camera.configure(camera.create_video_configuration(
            sensor={'output_size': (1296, 972), 'bit_depth': 10},
            main={'size': (1280, 960), 'format': 'RGB888'},
            transform=Transform(hflip=args.hflip, vflip=args.vflip),
            controls={'FrameDurationLimits': (33333, 33333)}, queue=False))
        camera.start()
        time.sleep(2)
        print(camera.camera_configuration(), flush=True)
        for index, (name, size, path) in enumerate(paths, 1):
            print(f'\n[{index}/{len(paths)}] {path.name}', flush=True)
            model_output = output / name
            model_output.mkdir()
            try:
                rows.append(profile_model(np, cv2, torch, ops, ort, camera, path, size, args, model_output))
                save_csv(output / 'summary.csv', rows, list(rows[0]))
            except Exception as exc:
                errors.append((path.name, str(exc)))
                print(f'  ERROR: {exc}', flush=True)
            if index < len(paths):
                time.sleep(args.cooldown)
    finally:
        camera.close()
    if errors:
        save_csv(output / 'errors.csv', [dict(model=m, error=e) for m, e in errors], ['model', 'error'])
    print(f'\nSaved: {output}  (success={len(rows)}, failed={len(errors)})')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
