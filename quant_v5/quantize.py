"""Run: python quantize.py (paths are relative to this script)."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile

BASE = Path(__file__).resolve().parent


def local_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE / path


@contextmanager
def ascii_workspace(root=None):
    """Keep native ONNX file operations and their temp files on ASCII paths."""
    if root is None:
        root = (Path(os.environ.get('PUBLIC', 'C:/Users/Public')) / 'Documents' / 'onnx_quant_work'
                if os.name == 'nt' else Path(tempfile.gettempdir()))
    root = Path(root).resolve()
    if not str(root).isascii():
        raise ValueError('Use an ASCII-only --work-dir, for example C:/onnx_quant_work')
    try:
        root.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise PermissionError(f'Cannot create {root}. Pass --work-dir with a writable ASCII path.') from exc
    previous = tempfile.tempdir
    with tempfile.TemporaryDirectory(prefix='quant_', dir=str(root)) as folder:
        try:
            tempfile.tempdir = folder
            yield Path(folder)
        finally:
            tempfile.tempdir = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', default='best.onnx')
    parser.add_argument('out_prefix', nargs='?', default='best')
    parser.add_argument('--calibration', default='best_int8_calibration')
    parser.add_argument('--work-dir', default=None,
                        help='Writable ASCII temporary directory; usually no override is needed.')
    parser.add_argument('--head-prefix', default='/model.23/',
                        help='Keep this detection head in FP32, as in the original script.')
    args = parser.parse_args()

    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src = local_path(args.model)
    out = local_path(args.out_prefix)
    calibration = local_path(args.calibration)
    if not src.is_file():
        raise FileNotFoundError(f'Model not found: {src}')

    # Read each prepared subset in full. Never shuffle/truncate one into the other.
    jobs = []
    for method, folder, expected in (
        (CalibrationMethod.MinMax, 'calibration_minmax', 150),
        (CalibrationMethod.Percentile, 'calibration_percentile', 50),
    ):
        image_dir = calibration / folder / 'images'
        files = sorted(p for p in image_dir.glob('*')
                       if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        if not files:
            raise FileNotFoundError(f'No calibration images: {image_dir}')
        if len(files) != expected:
            print(f'WARNING: {folder}: expected {expected} images, found {len(files)}.')
        print(f'{method.name}: {len(files)} images, '
              f'{sum(p.name.startswith("real_") for p in files)} real images', flush=True)
        # Fail before quantization if an image is unreadable or has the wrong size.
        for path in files:
            im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape[:2] != (192, 640):
                raise ValueError(f'Image must be readable and 640x192: {path}')
        jobs.append((method, files))

    class Reader(CalibrationDataReader):
        def __init__(self, files, name):
            self.it = iter(files)
            self.name = name

        def get_next(self):
            path = next(self.it, None)
            if path is None:
                return None
            im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError(f'Cannot read image: {path}')
            im = im[:, :, ::-1]  # BGR -> RGB
            x = np.ascontiguousarray(im.transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
            return {self.name: x}

    out.parent.mkdir(parents=True, exist_ok=True)
    pre = Path(str(out) + '_pre.onnx')
    with ascii_workspace(args.work_dir) as work:
        print(f'Preprocessing in: {work}', flush=True)
        # Python loads Unicode paths; native shape inference only sees ASCII paths.
        original = onnx.load(str(src))
        opset = next(v.version for v in original.opset_import if v.domain in ('', 'ai.onnx'))
        print(f'Source ONNX opset: {opset}', flush=True)
        if opset < 13:
            # Per-channel Q/DQ requires the axis attribute introduced in opset 13.
            # Convert the graph too: changing only opset_import breaks older operators.
            original = onnx.version_converter.convert_version(original, 13)
            print('Converted working model to opset 13 for per-channel QDQ.', flush=True)
        onnx.checker.check_model(original)
        onnx.save_model(original, str(work / 'input.onnx'))
        quant_pre_process(str(work / 'input.onnx'), str(work / 'pre.onnx'),
                          skip_symbolic_shape=True)
        shutil.copyfile(work / 'pre.onnx', pre)
    model = onnx.load(str(pre))
    if len(model.graph.input) != 1:
        raise ValueError('Expected one model input.')
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    expected_shape = (1, 3, 192, 640)
    if (inp.type.tensor_type.elem_type != onnx.TensorProto.FLOAT or len(dims) != 4
            or any(d.HasField('dim_value') and d.dim_value != size
                   for d, size in zip(dims, expected_shape))):
        raise ValueError('Expected float32 input compatible with [1, 3, 192, 640].')

    head = [n for n in model.graph.node if n.name.startswith(args.head_prefix)]
    if not head:
        raise ValueError(f'No nodes match {args.head_prefix!r}. '
                         'Check the detection head node names and pass --head-prefix.')
    if os.environ.get('HEAD', 'all') == 'all':
        exclude = [n.name for n in head]
    else:
        exclude = [n.name for n in head
                   if n.op_type not in ('Conv', 'Sigmoid', 'Mul')
                   or n.name.endswith('.2/Conv')]

    for method, files in jobs:
        target = Path(str(out) + f'_int8_{method.name.lower()}.onnx')
        print(f'Quantizing {method.name} -> {target.name}', flush=True)
        with ascii_workspace(args.work_dir) as work:
            shutil.copyfile(pre, work / 'pre.onnx')
            quantize_static(
                str(work / 'pre.onnx'), str(work / 'quantized.onnx'), Reader(files, inp.name),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                per_channel=True, calibrate_method=method, nodes_to_exclude=exclude,
                extra_options={'ActivationSymmetric': False, 'CalibPercentile': 99.99},
            )
            # Saving alone does not guarantee the model is valid or executable.
            onnx.checker.check_model(onnx.load(str(work / 'quantized.onnx')))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            session = ort.InferenceSession(str(work / 'quantized.onnx'), options,
                                           providers=['CPUExecutionProvider'])
            sample = Reader(files[:1], session.get_inputs()[0].name).get_next()
            results = session.run(None, sample)
            if not all(np.isfinite(value).all() for value in results):
                raise ValueError(f'{method.name}: non-finite inference output.')
            del session
            shutil.copyfile(work / 'quantized.onnx', target)
        print(f'Validated and saved: {target} ({target.stat().st_size / 1e6:.2f} MB)', flush=True)
    print('Excluded head nodes:', len(exclude))


if __name__ == '__main__':
    main()
