# Weights

`best.pt` is the trained single-class (`license_plate`) YOLOv8n detector, 6.2 MB.

| Item | Value |
|---|---|
| Base model | YOLOv8n (COCO-pretrained), Ultralytics 8.4 |
| Training | 100 epochs, 640 px, batch 24, early-stop patience 20 |
| Checkpoint | Best epoch (88) by mAP@50-95 on validation |
| Validation at that epoch | precision 0.860 · recall 0.787 · mAP@50 0.827 · mAP@50-95 0.434 |
| SHA-256 | `aa1b1e41b9a7ac36df2c2c55d71877e6750c18af8d3eb85e8584f22b5077b1ec` |

Quick check:
```bash
python src/anonymize.py --weights weights/best.pt --source path/to/images --out outputs/blurred
```

**Licence note:** these weights are fine-tuned from Ultralytics YOLOv8, which is released under AGPL-3.0. Use of the weights follows the Ultralytics licence terms, separately from the MIT licence that covers this repository's own code.
