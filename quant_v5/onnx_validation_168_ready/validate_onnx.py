"""Compare this project's end-to-end ONNX models on validation_168.

Dependencies: python -m pip install numpy opencv-python onnxruntime
Run: python validate_onnx.py
All relative paths are resolved from this script's directory.
Outputs must be [1, N, 6]: x1,y1,x2,y2,score,class, already postprocessed.
AP uses a 101-point interpolated PR curve; this is a lightweight comparison
tool, not the full COCO evaluator (no crowd/area/maxDet breakdowns).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

BASE = Path(__file__).resolve().parent
THRESHOLDS = np.linspace(0.5, 0.95, 10)


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else BASE / path


def box_iou(gt, pred):
    low = np.maximum(gt[:, None, :2], pred[None, :, :2])
    high = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    inter = np.maximum(high - low, 0).prod(2)
    ga = np.maximum(gt[:, 2:] - gt[:, :2], 0).prod(1)
    pa = np.maximum(pred[:, 2:] - pred[:, :2], 0).prod(1)
    return inter / np.maximum(ga[:, None] + pa[None, :] - inter, 1e-12)


def match(gt, pred):
    correct = np.zeros((len(pred), len(THRESHOLDS)), dtype=bool)
    if not len(gt) or not len(pred):
        return correct
    overlaps = box_iou(gt, pred[:, :4])
    for k, threshold in enumerate(THRESHOLDS):
        # Score-ordered one-to-one matching: low-score boxes must not steal
        # matches from higher-score detections when constructing the PR curve.
        order = np.argsort(-pred[:, 4], kind='stable')
        used_g = set()
        for p in order:
            candidates = [g for g in range(len(gt))
                          if g not in used_g and overlaps[g, p] >= threshold]
            if candidates:
                g = max(candidates, key=lambda g: overlaps[g, p])
                correct[p, k] = True
                used_g.add(g)
    return correct


def ap101(recall, precision):
    rec = np.concatenate(([0.0], recall, [1.0]))
    prec = np.concatenate(([1.0], precision, [0.0]))
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    values = np.interp(grid, rec, prec)
    return float(np.sum((values[1:] + values[:-1]) * 0.5 * np.diff(grid)))


def summarize(records, conf):
    n_gt = sum(r['n_gt'] for r in records)
    scores = np.concatenate([r['scores'] for r in records])
    hits = np.concatenate([r['correct'] for r in records], axis=0)
    order = np.argsort(-scores, kind='stable')
    scores, hits = scores[order], hits[order]
    if len(scores) and n_gt:
        tp_curve = hits.cumsum(axis=0)
        fp_curve = (~hits).cumsum(axis=0)
        recall = tp_curve / n_gt
        precision = tp_curve / np.maximum(tp_curve + fp_curve, 1)
        aps = [ap101(recall[:, k], precision[:, k]) for k in range(10)]
    else:
        aps = [0.0] * 10
    # Match again at the operating threshold: excluded low-score detections
    # must not reserve a ground-truth box during high-confidence evaluation.
    tp = fp = 0
    empty = false_alarm = 0
    for r in records:
        pred = r['pred'][r['pred'][:, 4] >= conf]
        t = int(match(r['gt'], pred)[:, 0].sum())
        tp += t
        fp += len(pred) - t
        if not r['n_gt']:
            empty += 1
            false_alarm += int(len(pred) > 0)
    fn = n_gt - tp
    return dict(images=len(records),gt_boxes=n_gt,AP50=aps[0],mAP50_95=float(np.mean(aps)),
                precision=tp/max(tp+fp,1),recall=tp/max(n_gt,1),TP=tp,FP=fp,FN=fn,
                empty_images=empty,false_alarm_images=false_alarm)


def load_dataset(folder):
    paths = sorted(p for p in (folder / 'images').glob('*')
                   if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not paths:
        raise FileNotFoundError(f'No images in {folder / "images"}')
    data = []
    for path in paths:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (192,640):
            raise ValueError(f'Expected readable 640x192 image: {path}')
        label = folder / 'labels' / path.with_suffix('.txt').name
        rows = []
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            cls,cx,cy,w,h = map(float,line.split())
            if cls != 0 or not all(0 <= v <= 1 for v in (cx,cy,w,h)) or min(w,h)<=0:
                raise ValueError(f'Invalid person label: {label}')
            rows.append([(cx-w/2)*640,(cy-h/2)*192,(cx+w/2)*640,(cy+h/2)*192])
        x = np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1),dtype=np.float32)[None]/255.0
        data.append((path.name,x,np.asarray(rows,dtype=np.float32).reshape(-1,4)))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',nargs='*',default=[
        'best.onnx','best_int8_minmax.onnx','best_int8_percentile.onnx'])
    parser.add_argument('--data',default='validation_168')
    parser.add_argument('--conf',type=float,default=0.25,
                        help='Operating confidence for precision/recall (default 0.25).')
    parser.add_argument('--score-floor',type=float,default=0.001,
                        help='Keep low-confidence predictions for AP (default 0.001).')
    parser.add_argument('--out',default='validation_results')
    args = parser.parse_args()
    if not 0 <= args.score_floor <= args.conf <= 1:
        parser.error('Require 0 <= score-floor <= conf <= 1')
    paths=[resolve(m) for m in args.models]
    for path in paths:
        if not path.is_file():raise FileNotFoundError(path)
    data=load_dataset(resolve(args.data))
    out=resolve(args.out);out.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for path in paths:
        print(f'Evaluating {path.name}: {len(data)} images',flush=True)
        options=ort.SessionOptions();options.intra_op_num_threads=2
        # Small, self-contained models: loading bytes avoids native Unicode path issues.
        session=ort.InferenceSession(path.read_bytes(),options,providers=['CPUExecutionProvider'])
        inputs=session.get_inputs()
        if len(inputs)!=1 or inputs[0].type!='tensor(float)' or inputs[0].shape != [1,3,192,640]:
            raise ValueError(f'{path.name}: expected one static float32 [1,3,192,640] input.')
        records=[];per_image=[]
        for name,x,gt in data:
            raw=session.run(None,{inputs[0].name:x})[0]
            if raw.ndim!=3 or raw.shape[0]!=1 or raw.shape[2]!=6:
                raise ValueError(f'{path.name}: unsupported output {raw.shape}; expected [1,N,6].')
            pred=raw[0].copy()
            if not np.isfinite(pred).all():raise ValueError(f'{path.name}: non-finite output')
            pred=pred[(pred[:,4]>=args.score_floor)&(pred[:,5]==0)]
            pred[:,[0,2]]=pred[:,[0,2]].clip(0,640)
            pred[:,[1,3]]=pred[:,[1,3]].clip(0,192)
            pred=pred[np.argsort(-pred[:,4],kind='stable')]
            correct=match(gt,pred)
            records.append(dict(name=name,gt=gt,pred=pred,n_gt=len(gt),scores=pred[:,4],correct=correct))
            high=pred[pred[:,4]>=args.conf];tp=int(match(gt,high)[:,0].sum())
            per_image.append(dict(image=name,gt=len(gt),detections=len(high),TP=tp,
                                  FP=len(high)-tp,FN=len(gt)-tp,conf=args.conf))
        subsets=[('all',records),('real',[r for r in records if r['name'].startswith('real_')])]
        for group,subset in subsets:
            if not subset:continue
            result=dict(model=path.name,subset=group,conf=args.conf,score_floor=args.score_floor,
                        size_MB=path.stat().st_size/1e6,**summarize(subset,args.conf))
            summaries.append(result)
            print(f'  {group}: AP50={result["AP50"]:.4f} mAP50-95={result["mAP50_95"]:.4f} '
                  f'P={result["precision"]:.4f} R={result["recall"]:.4f} '
                  f'TP={result["TP"]} FP={result["FP"]} FN={result["FN"]}',flush=True)
        with (out/(path.stem+'_per_image.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=per_image[0].keys());writer.writeheader();writer.writerows(per_image)
        del session
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0].keys());writer.writeheader();writer.writerows(summaries)
    (out/'settings.json').write_text(json.dumps(dict(
        data=str(resolve(args.data)),models=[str(p) for p in paths],conf=args.conf,
        score_floor=args.score_floor,iou_thresholds=THRESHOLDS.tolist(),
        preprocessing='RGB float32 /255 NCHW; fixed 640x192; no resize/letterbox',
        postprocessing='model output [1,N,6] xyxy/score/class; no extra NMS',
        AP='101-point interpolated precision envelope, trapezoidal integral; lightweight evaluator',
        scope='accuracy only; not an inference speed benchmark',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Results: {out}',flush=True)


if __name__=='__main__':
    main()
