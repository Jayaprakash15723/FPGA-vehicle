"""Compare SqueezeDet (existing repo) with YOLOv8 and YOLOv6 (optional).

Usage (PowerShell):
  python compare_models.py --images "SqueezeDet-PyTorch/data/samples/kitti/testing/image_2" --out compare_results

The script will attempt to import ultralytics (YOLOv8). YOLOv6 support is optional and will be used only if the
`yolov6` Python package (or a compatible API) is available.

Outputs:
  compare_results/<model_name>/*.png  # visualized detections
  compare_results/timings.csv         # per-image per-model timing (ms)

This script is written to work on Windows PowerShell; install dependencies with the provided README notes.
"""

import os
import time
import argparse
from pathlib import Path
import csv

import cv2
import numpy as np

import torch

# Import SqueezeDet internals from the local repo
import sys
ROOT = Path(__file__).resolve().parent
SQUEEZEDIR = ROOT / 'SqueezeDet-PyTorch' / 'src'
sys.path.insert(0, str(SQUEEZEDIR))

from demo import demo  # not used directly but ensures path
from datasets.kitti import KITTI
from engine.detector import Detector
from model.squeezedet import SqueezeDet
from utils.config import Config
from utils.model import load_model

try:
    from ultralytics import YOLO
    HAVE_YOLOV8 = True
except Exception:
    HAVE_YOLOV8 = False

# YOLOv6 is optional and environment dependent; try import but don't fail if not present
try:
    import yolov6
    HAVE_YOLOV6 = True
except Exception:
    HAVE_YOLOV6 = False


def load_squeezedet(cfg, model_path):
    cfg.load_model = model_path
    cfg.gpus = [-1]
    dataset = KITTI('val', cfg)
    cfg = Config().update_dataset_info(cfg, dataset)
    model = SqueezeDet(cfg)
    model = load_model(model, cfg.load_model)
    detector = Detector(model.to(cfg.device), cfg)
    return detector, dataset


def visualize_and_save(image_bgr, det, class_names, out_path):
    # det: dict with 'boxes' (N,4) as [xmin,ymin,xmax,ymax], 'scores', 'class_ids'
    img = image_bgr.copy()
    if det is None:
        cv2.imwrite(str(out_path), img)
        return

    boxes = det['boxes']
    scores = det['scores']
    class_ids = det['class_ids']

    for cls, box, score in zip(class_ids, boxes, scores):
        cls = int(cls)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{class_names[cls]}: {score:.2f}"
        cv2.putText(img, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(str(out_path), img)


def run_comparison(images_dir, out_dir, squeezedet_model_path=None, max_images=50):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timings_path = out_dir / 'timings.csv'
    fieldnames = ['image', 'model', 'time_ms', 'num_dets']

    # Prepare images list
    image_paths = sorted(Path(images_dir).glob('*.png'))[:max_images]
    if len(image_paths) == 0:
        print('No PNG images found in', images_dir)
        return

    # Load SqueezeDet
    cfg = Config()
    if squeezedet_model_path is None:
        squeezedet_model_path = str((ROOT / 'SqueezeDet-PyTorch' / 'models' / 'squeezedet_kitti_epoch280.pth'))

    print('Loading SqueezeDet...')
    detector, dataset = load_squeezedet(cfg, squeezedet_model_path)
    squeezedet_dir = out_dir / 'squeezedet'
    squeezedet_dir.mkdir(exist_ok=True)

    # Prepare YOLOv8
    if HAVE_YOLOV8:
        print('Loading YOLOv8...')
        yolo8 = YOLO('yolov8n.pt')  # use small pretrained model from ultralytics if available
        yolo8_dir = out_dir / 'yolov8'
        yolo8_dir.mkdir(exist_ok=True)
    else:
        print('YOLOv8 (ultralytics) not installed; skipping YOLOv8.')

    # YOLOv6 optional
    if HAVE_YOLOV6:
        print('YOLOv6 support detected; running YOLOv6 where possible.')
        yolo6_dir = out_dir / 'yolov6'
        yolo6_dir.mkdir(exist_ok=True)
    else:
        print('YOLOv6 not available; skipping YOLOv6.')

    with open(timings_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            image_id = img_path.stem

            # Run SqueezeDet
            batch_image = img_rgb.astype('float32')
            image_meta = {'image_id': image_id, 'orig_size': np.array(img_rgb.shape, dtype=np.int32)}
            preprocess = dataset.preprocess
            img_proc, image_meta_proc, _ = preprocess(batch_image, image_meta)
            image_tensor = torch.from_numpy(img_proc.transpose(2, 0, 1)).unsqueeze(0).to(cfg.device)
            image_meta_t = {k: torch.from_numpy(v).unsqueeze(0).to(cfg.device) if isinstance(v, np.ndarray)
                            else [v] for k, v in image_meta_proc.items()}
            inp = {'image': image_tensor, 'image_meta': image_meta_t}

            start = time.time()
            results = detector.detect(inp)
            t_ms = (time.time() - start) * 1000.0
            det = results[0] if len(results) > 0 else None
            num_dets = 0 if det is None else (0 if det.get('boxes') is None else len(det['boxes']))
            out_path = squeezedet_dir / (image_id + '.png')
            visualize_and_save(img, det, cfg.class_names, out_path)
            writer.writerow({'image': image_id, 'model': 'squeezedet', 'time_ms': f"{t_ms:.2f}", 'num_dets': num_dets})

            # YOLOv8
            if HAVE_YOLOV8:
                start = time.time()
                res = yolo8.predict(img, imgsz=640, device='cpu')
                t_ms = (time.time() - start) * 1000.0
                # ultralytics returns results with boxes in xyxy
                boxes = []
                scores = []
                class_ids = []
                for r in res:
                    for det in r.boxes.data.tolist():
                        x1, y1, x2, y2, score, cls = det
                        boxes.append([x1, y1, x2, y2])
                        scores.append(score)
                        class_ids.append(int(cls))
                det_dict = {'boxes': np.array(boxes), 'scores': np.array(scores), 'class_ids': np.array(class_ids)} if len(boxes) > 0 else None
                out_path = yolo8_dir / (image_id + '.png')
                class_names = [str(i) for i in range(1000)]
                visualize_and_save(img, det_dict, class_names, out_path)
                writer.writerow({'image': image_id, 'model': 'yolov8', 'time_ms': f"{t_ms:.2f}", 'num_dets': 0 if det_dict is None else len(det_dict['boxes'])})

            # YOLOv6 - best-effort only
            if HAVE_YOLOV6:
                try:
                    start = time.time()
                    # This is best-effort; API may vary.
                    y6 = yolov6.load('yolov6n.pt')
                    preds = y6.predict(img)
                    t_ms = (time.time() - start) * 1000.0
                    # Expect preds to contain boxes in xyxy
                    boxes = preds[0].boxes if hasattr(preds[0], 'boxes') else []
                    # Normalize to expected format
                    out_path = yolo6_dir / (image_id + '.png')
                    # Fallback: save original image (no visualization)
                    cv2.imwrite(str(out_path), img)
                    writer.writerow({'image': image_id, 'model': 'yolov6', 'time_ms': f"{t_ms:.2f}", 'num_dets': len(boxes) if boxes is not None else 0})
                except Exception as e:
                    print('YOLOv6 run failed for image', image_id, e)

    print('Finished. Results in', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', required=False, default=str(ROOT / 'SqueezeDet-PyTorch' / 'data' / 'samples' / 'kitti' / 'testing' / 'image_2'))
    parser.add_argument('--out', required=False, default=str(ROOT / 'compare_results'))
    parser.add_argument('--squeezedet_model', required=False, default=None)
    parser.add_argument('--max_images', required=False, type=int, default=20)
    args = parser.parse_args()

    run_comparison(args.images, args.out, squeezedet_model_path=args.squeezedet_model, max_images=args.max_images)
