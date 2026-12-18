"""Detect licence plates with a YOLOv8 model and blur them with a size-adaptive Gaussian kernel.

Usage:
    python src/anonymize.py --weights weights/best.pt --source path/to/images --out outputs/blurred
    python src/anonymize.py --weights weights/best.pt --source photo.jpg --conf 0.10
"""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

if __package__:
    from .review import review_target
else:
    from review import review_target


def adaptive_kernel(box_width: int, min_k: int = 15, ratio: int = 3) -> int:
    """Kernel ~1/3 of the plate width, at least `min_k`, always odd (OpenCV requirement)."""
    k = max(min_k, box_width // ratio)
    return k + 1 if k % 2 == 0 else k


def blur_boxes(img, boxes_xyxy):
    """Blur each (x1, y1, x2, y2) box in place, clamped to the image bounds. Returns the number blurred."""
    h, w = img.shape[:2]
    n = 0
    for x1, y1, x2, y2 in boxes_xyxy:
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        k = adaptive_kernel(x2 - x1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (k, k), 0)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--source", required=True, help="image file or folder")
    ap.add_argument("--out", default="outputs/blurred")
    ap.add_argument("--conf", type=float, default=0.10,
                    help="detection threshold; low on purpose because a missed plate is a privacy leak")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    total_imgs = total_plates = 0
    # Never put frames without boxes in the same folder as blurred candidates.
    with (out / "review.csv").open("x", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(["candidate", "boxes", "review_required"])
        for r in model.predict(source=args.source, conf=args.conf, imgsz=args.imgsz, stream=True, verbose=False):
            img = r.orig_img.copy()
            count = blur_boxes(img, r.boxes.xyxy.tolist())
            target = review_target(out, total_imgs + 1, r.path, count)
            target.parent.mkdir(exist_ok=True)
            if target.exists() or not cv2.imwrite(str(target), img):
                raise OSError(f"Could not safely write {target}")
            writer.writerow([str(target.relative_to(out)), count, "yes"])
            total_imgs += 1
            total_plates += count
    print(f"{total_imgs} images for review, {total_plates} boxes blurred -> {out}")


if __name__ == "__main__":
    main()
