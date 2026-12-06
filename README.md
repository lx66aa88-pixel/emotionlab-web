# EmotionLab

**Seven-class facial expression recognition that runs entirely in your browser.**
A three-model residual CNN ensemble trained on FER2013, exported to ONNX, and served by a
static web app: photos and camera frames never leave the device.

**[Try the live demo](https://lx66aa88-pixel.github.io/emotionlab-web/)** · [中文说明](README.zh-CN.md)

![Photo and live modes of the EmotionLab web app](docs/assets/demo.webp)

- **73.9% on the held-out FER2013 PrivateTest** (2653/3589, macro F1 73.9%), evaluated once
  after the model was frozen; 72.6% on PublicTest, which was used for model selection. Three
  small-image ResNet18s with horizontal-flip test-time augmentation; the basic CNN reached 54.2%.
- **Runs locally in the browser**: YuNet face detection and the ensemble run in a Web Worker
  with ONNX Runtime Web; no server, no upload.
- **Faithful port, verified**: the browser reproduces the original Python backend's 48×48
  model inputs byte for byte, and the ONNX ensemble predicts the same class as PyTorch on
  all 3,589 PublicTest images.

## Quick start

Requirements: Node.js 24 (other recent versions likely work). The ONNX weights are in
`models/onnx/`, so the app runs straight from a clone.

```sh
cd web
npm install
npm run dev        # http://localhost:5173
```

`npm test` compares the browser pipeline with the original backend, and `npm run build`
produces a static site in `web/dist/` for any static host. The live demo is that build,
deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main`.

To rebuild the weights from the PyTorch checkpoints (Python 3.12; the export is
byte-identical to the committed files):

```sh
pip install -r tools/requirements.txt
python tools/export_onnx.py --checkpoints /path/to/checkpoints
python tools/verify_onnx.py --checkpoints /path/to/checkpoints
```

## Results

![Model card: held-out accuracy, accuracy ladder, per-class F1, confusion matrix and limitations](docs/assets/model-card.webp)

| Model (FER2013 PublicTest, 3,589 images) | Correct | Accuracy |
| --- | ---: | ---: |
| Basic CNN | 1947 | 54.2% |
| ResNet18 · t3 (width 16, Adam, fine-tuned) | 2453 | 68.3% |
| ResNet18 · w16 (width 16, SGD, warm-up + cosine) | 2459 | 68.5% |
| ResNet18 · w32 (width 32, SGD, warm-up + cosine) | 2511 | 70.0% |
| **Ensemble: w32 + t3 + w16, each on raw and flipped input** | **2606** | **72.6%** |

Single models are shown on the raw image. Per-class F1 of the ensemble: Happy 0.89,
Surprise 0.85, Disgust 0.77, Angry 0.67, Neutral 0.65, Sad 0.63, Fear 0.59. Most errors are
confusions among Fear, Sad and Neutral.

PublicTest was also used to choose models and epochs, so these numbers are optimistic. The
held-out PrivateTest split was evaluated once, after the ensemble was frozen and never for
selection ([record](models/onnx/private_test.json)):

| FER2013 PrivateTest, 3,589 images | Correct | Accuracy |
| --- | ---: | ---: |
| ResNet18 · t3, raw + flipped | 2526 | 70.4% |
| ResNet18 · w16, raw + flipped | 2545 | 70.9% |
| ResNet18 · w32, raw + flipped | 2589 | 72.1% |
| **Ensemble (the shipped model)** | **2653** | **73.9%** |

Macro F1 on PrivateTest is 73.9%; per class: Happy 0.91, Surprise 0.84, Disgust 0.82,
Neutral 0.72, Angry 0.67, Sad 0.62, Fear 0.59. Most errors are among Sad, Fear and Neutral:
Sad is taken for Neutral 96 times, Fear for Sad 79 times and Neutral for Sad 75 times.

![Confusion matrix on the held-out PrivateTest: rows are true labels, cells the share predicted as each class](docs/assets/confusion-matrix.webp)

## How it works

```mermaid
flowchart LR
  A["Photo or camera frame"] --> B["YuNet at 960 px and 320 px<br/>merge + NMS"]
  B --> C["Square crop 1.25×<br/>edge padding, grayscale<br/>Lanczos 48×48"]
  C --> D["w32 · t3 · w16<br/>raw + mirrored"]
  D --> E["Mean of 6 softmax outputs<br/>→ 7 classes"]
```

| Mode | Behaviour |
| --- | --- |
| Photo | Detects up to 32 faces, shows each face's 48×48 model input and seven probabilities. |
| Live | Samples the camera at up to 960 px, follows one face (IoU ≥ 0.15, click to switch), skips blurry or dark crops, smooths probabilities with an EMA (α = 0.45). While a face is followed, the next frame is searched only in a small window around its last box (about 5 ms instead of 40 ms), with a full-frame scan every 0.5–2 s; about 15 fps with a 640×480 camera on an M1 Pro Mac (single-threaded WASM). Add `?debug=1` to the URL to see per-frame timing (p50/p95, detection vs classification) on your own device. |

## Verification

| Check | Result |
| --- | --- |
| ONNX ensemble vs PyTorch, FER2013 PublicTest | 2606/3589 for both; same class on 3589/3589; max probability difference 7.3e-6 |
| ONNX vs PyTorch, 4,000 synthetic inputs | same class on all; max difference 1e-5 (ensemble), 1e-4 (logits) |
| Export reproducibility | `tools/export_onnx.py` output is byte-identical across runs; checkpoints are checked against a frozen manifest first |
| Browser preprocessing vs Pillow | LANCZOS resize and RGB→L conversion: identical bytes |
| Browser pipeline vs original backend, 4 photos (0–4 faces) | same faces in the same order; boxes within 2e-5 px; crops identical; 48×48 inputs identical; probabilities within 2e-7 |
| Same check through the UI in headless Chrome | displayed 48×48 inputs identical to the backend's |

Details: [models/onnx/README.md](models/onnx/README.md) and [web/README.md](web/README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `tools/export_onnx.py` | Checkpoint → ONNX export (three models, fused ensemble, YuNet with dynamic input) |
| `tools/verify_onnx.py` | ONNX vs PyTorch equivalence, PublicTest accuracy, the one-time PrivateTest evaluation |
| `models/onnx/` | ONNX weights (ensemble, three single models, YuNet with dynamic input), manifest and verification record |
| `models/yunet/` | YuNet 2023mar face detector, MIT licensed |
| `web/` | Vite + React + TypeScript app, Web Worker inference, parity tests |
| `docs/assets/` | Screenshots used in this README |

## Responsible use

The model reports the facial expression category in an image. It cannot tell what a person
actually feels or their mental state. FER2013 is a small, noisy, imbalanced set of 48×48 web
images, and accuracy on everyday photos and webcam frames has not been validated; lighting,
pose, occlusion and demographics all affect the output. Do not use it to judge, screen or
monitor people.

## Background

The models were trained in EmotionLab, a university course project from autumn 2026
([original archive](https://github.com/lx66aa88-pixel/EmotionLab)). This repository is an
independent open-source rebuild of its inference side, made after the course project ended:
verified ONNX export, a browser-only app and the tests that tie them to the original.

## Credits and license

Code is released under the [MIT License](LICENSE). Third-party components keep their own
terms: YuNet (MIT, [models/yunet/LICENSE](models/yunet/LICENSE)), Archivo and IBM Plex Mono
(SIL OFL, `web/src/assets/fonts/`). The ONNX weights in `models/onnx/` are shared for
research and education. They were trained on FER2013 (ICML 2013 challenge), whose terms
also apply to them; check those terms before any other use. Sample
and test photos are NASA images (STS-135 crew portrait; Eileen Collins portrait via
scikit-image).
