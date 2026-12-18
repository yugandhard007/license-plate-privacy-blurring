# Licence Plate Detection & Privacy Blurring (YOLOv8)

Detect licence plates in vehicle images and apply adaptive blur. At a confidence threshold of 0.10, recall is about 94%. Review outputs before sharing because the detector can miss plates.

[Read the case study and watch the demo](https://yugandhard007.github.io/projects/license-plate-blurring.html)

![Demo: detect and blur plates, threshold trade-off](assets/demo.gif)

[Full 1-minute demo video (MP4)](assets/demo.mp4) · ![Before and after](assets/before_after_blur.jpg)

![YOLOv8](https://img.shields.io/badge/YOLOv8n-Ultralytics-111?logo=yolo) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

## TL;DR
- **Data audit first.** Set operations on file names found **1,197 unlabelled images and 288 orphan labels**. Visual inspection showed many of the unlabelled images *did* contain plates, which would have taught the model to ignore plates. All of them were removed.
- **YOLOv8n fine-tuned** from COCO weights on 22,462 cleaned images (100 epochs, 640 px, T4 GPU). The detector has 3.0M parameters. Measure latency on the target device before deployment.
- **Test set: precision 0.927, recall 0.845, mAP@50 0.901, mAP@50-95 0.623.**
- **Recall-first threshold.** A missed plate is a privacy leak, while an extra blur can hide useful details. So the system runs at **conf 0.10 instead of the F1-optimal 0.42**, which raises recall to about 0.94.
- **Holds up on unseen data.** On the public OpenALPR end-to-end benchmark (330 EU and US photos, none used in training) it finds **327 of 330 labelled plates (99.1%)** at IoU 0.5 and conf 0.10. These are mostly clear, close-up shots, so read this as an easy-case check, not a replacement for the test set.
- **Adaptive blur.** The kernel scales to about a third of the plate width, with a minimum kernel of 15 pixels. Inspect the output for residual legibility.

## What two fewer misses cost

[Move the threshold on the portfolio](https://yugandhard007.github.io/#vision-demo) · [Recorded results](results/thresholds.json) · [Reproduction script](src/threshold_audit.py)

I ran the saved weights on 108 EU and 222 US images in [OpenALPR benchmarks](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend). The scene previews come from the four original panels in this repository and are separate from the benchmark. No benchmark images or plate text are distributed here.

| Confidence | Labelled hits | Misses | Extra boxes |
|---|---:|---:|---:|
| 0.10 | 327 | 3 | 93 |
| 0.25 | 326 | 4 | 39 |
| 0.42 | 325 | 5 | 26 |

One labelled plate per image. A hit requires IoU ≥ 0.50. Extra boxes include other vehicles without labels, so a precision estimate would be misleading. Moving from 0.42 to 0.10 recovered two labelled plates at the cost of 67 more boxes to inspect. Median model inference was 26.48 ms on an ARM64 Mac CPU at image size 640, batch one, excluding input and output. Timings vary by machine.

```bash
python src/threshold_audit.py --root /path/to/benchmarks/endtoend --output local-curve.json
python -m unittest discover -s tests
```

For each confidence from 0.05 to 1.00, the JSON records integer percentage, labelled hits and extra boxes. Each example contains detections as x1, y1, x2, y2, confidence and class ID on an 800 × 400 image. Test run used PyTorch 2.7.1 and Ultralytics 8.4.246.

### Review before sharing

Run the CLI into a fresh, private output folder. It writes candidates to `detected/`, and frames without detections to `no-detections/`. The latter contain **unmodified image content**. Do not publish either folder automatically. Check every row in `review.csv` for missed plates and legible text. For video, each frame becomes a separate PNG, so allow enough disk space. Existing manifests cause the command to stop.

## Pipeline
```
raw dataset ──► audit (stems, label format, box overlay) ──► clean set
      ──► YOLOv8n fine-tune (resume-safe checkpoints) ──► test-set evaluation (once)
      ──► detect @ conf 0.10 ──► adaptive Gaussian blur ──► anonymised images
```

## Results
| Metric | Validation (1,073 imgs) | Test (386 imgs) |
|---|---|---|
| Precision | 0.857 | **0.927** |
| Recall | 0.790 | **0.845** |
| mAP@50 | 0.825 | **0.901** |
| mAP@50-95 | 0.432 | **0.623** |

Test scores are higher than validation because the splits differ. Validation is mostly hard CCTV and toll-booth footage (noise, low light, motorbike plates), while test is mostly clean web photos. So treat the **test numbers as an upper bound** and validation as the conservative estimate.

| Training curves | Recall vs confidence |
|---|---|
| ![results](assets/results.png) | ![recall curve](assets/boxr_curve.png) |

## Key design decisions
| Decision | Why |
|---|---|
| YOLOv8n, not a larger model | Target is low-power hardware; transfer learning does most of the work (mAP@50 0.51 after one epoch) |
| Drop all unlabelled images | A plate image with no label teaches the detector "this is background", which poisons the model |
| Single class, no "no-plate" class | Background is implicit in detection; a phantom class wastes capacity and distorts mAP |
| conf = 0.10 at deployment | False negatives defeat the purpose; false positives are harmless over-blurring |
| Kernel ≈ plate width / 3 (min 15, odd) | A fixed kernel leaves large close-up plates readable |

## Run it
```bash
pip install -r requirements.txt
# trained weights are included: weights/best.pt (see weights/README.md)
python src/anonymize.py --weights weights/best.pt --source path/to/images --out outputs/blurred
```
To reproduce training, follow `notebooks/license_plate_detection_blurring.ipynb`. The dataset layout is described in `data/README.md`.

## Repository structure
```
├── notebooks/license_plate_detection_blurring.ipynb   # audit → training → evaluation → blurring
├── src/anonymize.py                                   # command-line detector + adaptive blur
├── src/eval_openalpr.py                               # recall on the unseen OpenALPR benchmark
├── app/demo.py                                        # Streamlit demo (threshold slider, close-ups)
├── assets/                                            # curves, confusion matrix, sample predictions
├── weights/best.pt                                    # trained YOLOv8n plate detector (6.2 MB)
├── data/README.md · weights/README.md
└── requirements.txt · LICENSE
```

## Limitations and next steps
- Small and distant plates are the main source of misses. Even at conf 0.10 a small residual leak remains.
- Tight box placement (mAP@50-95) is the weakest skill. That's fine for blurring, but it would matter for an OCR stage.
- Blur adequacy was checked visually. **Next:** run OCR on the blurred regions and confirm it reads nothing.
- **Next:** ONNX / TensorRT export for on-camera anonymisation, a YOLOv8s speed-vs-accuracy comparison, and video support with tracking.

## Tech stack
Python · Ultralytics YOLOv8 · PyTorch · OpenCV · Streamlit · Google Colab (T4)

Demo images are from the [OpenALPR benchmarks](https://github.com/openalpr/benchmarks) (AGPL-3.0) and are not stored in this repository.

---
**Yugandhar Dhande** · [LinkedIn](https://www.linkedin.com/in/yugandhar-dhande/) · [GitHub](https://github.com/yugandhard007)
