"""Recompute the EU/US held-out recall curve and four separate portfolio examples."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median

import cv2
import torch
import ultralytics
from ultralytics import YOLO

from eval_openalpr import iou


def collect(root):
    torch.set_num_threads(4)
    model = YOLO("weights/best.pt")
    torch.set_num_threads(4)

    def predict(frame):
        return model.predict(frame, device="cpu", conf=0.05, imgsz=640, verbose=False)[0]

    montage = cv2.imread("assets/before_after_blur.jpg")
    h, w = montage.shape[:2]
    assert (w, h) == (1600, 1600)
    examples = []
    for row in range(4):
        result = predict(montage[row*400:(row+1)*400, :800].copy())
        boxes = [[round(v, 6) for v in box] for box in result.boxes.data.tolist()]
        print("Panel", row, boxes, flush=True)
        examples.append(boxes)

    records = []
    for country in ("eu", "us"):
        for file in sorted((root / country).glob("*.jpg")):
            label = file.with_suffix(".txt").read_text().splitlines()
            assert len(label) == 1, file
            x, y, width, height = map(int, label[0].split()[1:5])
            truth = [x, y, x + width, y + height]
            result = predict(str(file))
            boxes = result.boxes.data.tolist()
            matches = [c for x1,y1,x2,y2,c,_ in boxes if iou([x1,y1,x2,y2], truth) >= 0.5]
            records.append((country, max(matches, default=0), [b[4] for b in boxes], result.speed['inference']))
            if len(records) % 50 == 0:
                print(len(records),flush=True)
    assert len(records) == 330
    curve = []
    for point in range(5, 101):
        threshold = point/100
        hits = sum(c >= threshold for _, c, _, _ in records)
        boxes = sum(c >= threshold for _, _, preds, _ in records for c in preds)
        curve.append([point, hits, boxes-hits])
    return dict(n=len(records), examples=examples, curve=curve,
                median_ms=round(median(r[3] for r in records),2), machine=platform.machine(),
                torch=str(torch.__version__), ultralytics=ultralytics.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = collect(args.root)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results["median_ms"], [r for r in results["curve"] if r[0] in (10,25,42,70,90)])
