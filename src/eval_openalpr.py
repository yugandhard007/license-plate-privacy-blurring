"""Out-of-distribution check on the OpenALPR end-to-end benchmark (images never seen in training).

    git clone --depth 1 https://github.com/openalpr/benchmarks /tmp/openalpr-benchmarks
    python src/eval_openalpr.py --root /tmp/openalpr-benchmarks/endtoend

Each image has one labelled plate (`name.txt`: file x y w h text). A plate counts as found when a
detection at or above the threshold overlaps it with IoU >= 0.5. Other cars in the frame are not
labelled, so extra boxes are not counted as false positives here.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()
    model = YOLO(args.weights)
    rows = []
    for img in sorted(Path(args.root).glob("*/*.jpg")):
        x, y, w, h = map(int, img.with_suffix(".txt").read_text().split()[1:5])
        gt = [x, y, x + w, y + h]
        r = model.predict(str(img), conf=0.05, imgsz=640, verbose=False)[0]
        rows.append([(c, iou(b, gt)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())])
    print(f"{len(rows)} images")
    for th in (0.10, 0.25, 0.42):
        hit = sum(any(c >= th and i >= args.iou for c, i in p) for p in rows)
        print(f"conf {th:.2f}: labelled plates found {hit}/{len(rows)} = {hit / len(rows):.3f}")


if __name__ == "__main__":
    main()
