# EmotionLab Web

Seven-class facial expression recognition that runs entirely in the browser: no server,
no upload. A Web Worker runs YuNet face detection and the three-model EmotionLab
ensemble with ONNX Runtime Web (single-threaded WASM, so any static host works).
Live demo: https://lx66aa88-pixel.github.io/emotionlab-web/

- **Photo**: detects every face (up to 32), shows the exact 48×48 model input and seven
  class probabilities per face.
- **Live**: samples the camera at up to 960 px, follows one face across frames (IoU ≥ 0.15,
  click to switch), skips blurry or dark crops, and smooths probabilities (EMA, α = 0.45).
  While a face is followed, each frame searches only a small window around it; the full
  dual-scale scan runs on a click, when the face is lost, and every 0.5–2 s (about 65 ms
  per frame instead of 105 ms on an M1 Pro at 640×480).

## Run

```sh
cd web
npm install
npm run dev        # copies ../models/onnx into public/models, then starts Vite
npm test           # pipeline vs. the original Python backend
npm run build      # static site in dist/
```

`.github/workflows/pages.yml` runs the tests and the build on every push to `main` and
deploys `dist/` to GitHub Pages.

## Faithful to the original backend

`src/lib/raster.ts` and `src/lib/yunet.ts` port the backend's preprocessing rather than
approximating it: Pillow's fixed-point LANCZOS resampling and RGB→L conversion, OpenCV
4.11 `FaceDetectorYN` decoding and `NMSBoxes` (including float32 rounding), the dual-scale
detection at 960/320 px, and the 1.25× square crop with edge replication.

`tests/pipeline.test.ts` checks this against reference output produced by the original
Python code (`tests/fixtures/reference.json`):

| Check | Result (2026-12-06) |
| --- | --- |
| Pillow LANCZOS resize, RGB and L, up and down | identical bytes |
| Pillow `convert("L")` | identical bytes |
| Face count and order on 4 photos (0, 1, 1 and 4 faces) | identical |
| Detection boxes | max difference 2e-5 px |
| Square crops and padding | identical |
| 48×48 model inputs | identical bytes (0 differing pixels) |
| Ensemble probabilities | max difference 2e-7 |

The same holds through the UI in headless Chrome: the displayed 48×48 inputs match the
backend byte for byte. Photos in other formats can differ slightly because browsers and
Pillow decode JPEG differently.

## Layout

| Path | Role |
| --- | --- |
| `src/lib/raster.ts` | Pillow-exact grayscale, LANCZOS, square crop, quality gate |
| `src/lib/yunet.ts` | YuNet blob, decoding, NMS |
| `src/lib/pipeline.ts` | detect → crop → classify, photo and frame analysis |
| `src/lib/live.ts` | target selection, tracking window, smoothing |
| `src/worker.ts` | ONNX Runtime and the models, off the main thread |
| `src/components/` | photo and live panels, probability bars, input preview |

The model reports the facial expression category in an image. It cannot tell what a person
actually feels or their mental state.

Credits: FER2013 (training data), YuNet 2023mar (MIT, `../models/yunet/LICENSE`), Archivo and
IBM Plex Mono (SIL OFL, `src/assets/fonts/`), sample photo NASA STS-135 crew portrait.
