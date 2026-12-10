"""Run: python bench_pi.py (paths are relative to this script)."""
import argparse
from pathlib import Path
import subprocess
import time

BASE = Path(__file__).resolve().parent


def local_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE / path


def temp():
    try:
        result = subprocess.run(['vcgencmd', 'measure_temp'],
                                capture_output=True, text=True, timeout=5)
        return result.stdout.strip() or '?'
    except (OSError, subprocess.TimeoutExpired):
        return '?'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', default=[
        'best.onnx', 'best_int8_minmax.onnx', 'best_int8_percentile.onnx',
    ])
    parser.add_argument('--cooldown', type=float, default=20.0,
                        help='Seconds between measurements (default: 20).')
    args = parser.parse_args()
    if args.cooldown < 0:
        parser.error('--cooldown must be nonnegative')
    paths = [local_path(p) for p in args.models]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Model not found: {path}. Run quantize.py first.')

    import numpy as np
    import onnxruntime as ort

    x = np.random.default_rng(0).random((1, 3, 192, 640), dtype=np.float32)
    total = len(paths) * 2
    done = 0
    for path in paths:
        for threads in (4, 2):
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])
            inp = session.get_inputs()[0]
            if (len(session.get_inputs()) != 1 or inp.type != 'tensor(float)'
                    or len(inp.shape) != 4
                    or any(isinstance(d, int) and d != size
                           for d, size in zip(inp.shape, x.shape))):
                raise ValueError(f'{path.name}: expected float32 [1, 3, 192, 640] input.')
            for _ in range(10):
                session.run(None, {inp.name: x})
            elapsed = []
            for _ in range(100):
                start = time.perf_counter()
                session.run(None, {inp.name: x})
                elapsed.append((time.perf_counter() - start) * 1000)
            values = np.array(elapsed)
            print(f'{path.name:32s} threads {threads}: mean {values.mean():6.1f} ms  '
                  f'p50 {np.percentile(values, 50):6.1f}  '
                  f'p95 {np.percentile(values, 95):6.1f}  '
                  f'fps {1000 / values.mean():5.2f}  {temp()}', flush=True)
            del session
            done += 1
            if done < total:
                time.sleep(args.cooldown)


if __name__ == '__main__':
    main()
