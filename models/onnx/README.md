# EmotionLab ONNX models

Exported on 2026-12-06 from the frozen T3.8 PyTorch checkpoints
(`configs/inference/best_triple.json` in the original EmotionLab archive).
Exporter: torch 2.15.0, legacy TorchScript path (`dynamo=False`), opset 17,
dynamic batch axis. Every file passes `onnx.checker.check_model`.

## Files

| File | Size | Output | Use |
| --- | ---: | --- | --- |
| `emotionlab_ensemble.onnx` | 16.8 MB | `probabilities` [N,7] | **Web default.** w32 + t3 + w16, each on raw and horizontally flipped input; the six softmax outputs are averaged with equal weight. Flip is inside the graph. |
| `w32.onnx` | 11.2 MB | `logits` [N,7] | ResNet18 small-image, width 32, seed 101, epoch 93 (2,796,263 params) |
| `t3.onnx` | 2.8 MB | `logits` [N,7] | ResNet18 small-image, width 16, seed 42, epoch 56 (700,791 params) |
| `w16.onnx` | 2.8 MB | `logits` [N,7] | ResNet18 small-image, width 16, seed 101, epoch 97 (700,791 params) |
| `yunet_2023mar_dynamic.onnx` | 0.2 MB | cls/obj/bbox/kps at strides 8, 16, 32 | Face detector used by the web app: the MIT-licensed YuNet 2023mar from `../yunet/` with its fixed 640×640 input made dynamic |

`manifest.json` records the labels, the I/O contract, the source checkpoints and the
SHA-256 of every file. `tools/export_onnx.py` rebuilds all of them byte for byte, so
the committed files can be checked against the manifest and the original checkpoints.

## Reproduce

```sh
pip install -r tools/requirements.txt
python tools/export_onnx.py --checkpoints /path/to/EmotionLab/checkpoints
python tools/verify_onnx.py --checkpoints /path/to/EmotionLab/checkpoints   # ONNX vs PyTorch
python tools/verify_onnx.py --csv /path/to/icml_face_data.csv               # PublicTest accuracy
# --split PrivateTest is the one-time final evaluation; it has been run (private_test.json)
# and refuses to overwrite that record.
```

`export_onnx.py` has no dependency on the original project code. It redefines the
architecture with the original layer names, and it refuses to export unless each
checkpoint matches the frozen manifest: file SHA-256, format, epoch, labels,
preprocessing, parameter count and a digest over every tensor. On 2026-12-06 its
output was byte-identical to the files verified below. `verify_onnx.py` parses
PublicTest rows only and exits with 0 (pass), 1 (a check failed) or 2 (unusable input).

## Input contract

- Name `image`, shape `[N, 1, 48, 48]`, `float32`.
- Grayscale pixels divided by 255, so values lie in `[0, 1]`. No mean/std normalisation.
- The face must already be detected and cropped (the original app uses YuNet).
- Label order: `Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral`
  (愤怒、厌恶、恐惧、快乐、悲伤、惊喜、中立).

The ensemble output equals the original fusion rule
`log(mean of six probabilities)` from `evaluation/fusion.py`, without the log.

## Verification (2026-12-06)

Compared against the original frozen PyTorch `Ensemble` (SHA-256-checked weights,
deterministic CPU) on 4,000 synthetic inputs (uniform noise, smooth upsampled noise,
gradients, left/right-asymmetric images):

| Check | Result |
| --- | --- |
| Ensemble argmax agreement | 4000 / 4000 |
| Ensemble max abs probability difference | 1.02e-5 (mean 3.2e-7) |
| Single models, max abs logit difference | w32 9.8e-5 · t3 9.8e-5 · w16 8.9e-5 |
| Single models, argmax agreement | 4000 / 4000 each |
| Batch of 1 vs batched | max diff 2.4e-7 |
| onnxruntime 1.32 CPU, Apple Silicon | about 11 ms per face for the full ensemble |

### FER2013 PublicTest (2026-12-06)

The CSV's SHA-256 matched the frozen manifest. Only PublicTest rows were parsed
(`evaluation/fusion.load_public` refuses any other split); PrivateTest was not read.

| Model | Correct / 3589 | Accuracy |
| --- | ---: | ---: |
| PyTorch frozen ensemble (reference) | 2606 | 72.610755% |
| **ONNX `emotionlab_ensemble.onnx`** | **2606** | **72.610755%** |
| ONNX macro F1 | | 72.195390% (identical to record) |
| ONNX w32, raw / raw+flip | 2511 / 2531 | |
| ONNX t3, raw / raw+flip | 2453 / 2487 | |
| ONNX w16, raw / raw+flip | 2459 / 2502 | |

The ensemble predicted the same class as PyTorch on 3589/3589 samples, with a maximum
probability difference of 7.3e-6. The single-model raw counts match the historical
T3/T3.7 records.

### FER2013 PrivateTest, final evaluation (2026-12-06)

The original project reserved PrivateTest for an independent final evaluation and never
read it. It was evaluated exactly once, with the frozen ensemble above, by
`tools/verify_onnx.py --split PrivateTest`; full results, per-class precision/recall/F1
and the confusion matrix are in [`private_test.json`](private_test.json). Nothing was
changed afterwards.

| Model | Correct / 3589 | Accuracy |
| --- | ---: | ---: |
| **ONNX `emotionlab_ensemble.onnx`** | **2653** | **73.920312%** |
| Macro F1 | | 73.865343% |
| w32, raw / raw+flip | 2543 / 2589 | |
| t3, raw / raw+flip | 2473 / 2526 | |
| w16, raw / raw+flip | 2492 / 2545 | |

The script first confirmed that the ONNX files match `manifest.json` and that the data
is the frozen copy (SHA-256 `814f0782…`). With the owner's approval for this one run,
the read-lock ACE was lifted from the archive's `icml_face_data.csv.zip` (the CSV
itself was an iCloud placeholder that would not download), the CSV was extracted to a
temporary folder, the lock was restored immediately, and the extracted copy was deleted
after the run. Mode, size and mtime of both archive files were unchanged.

The dataset CSV carries a deliberate `group:everyone deny read` ACL from stage T9.2.1
to keep PrivateTest isolated. For this check, the owner approved temporarily removing
that exact ACE from the Desktop copy only. It was restored right after the run, and
the file's mode, size and mtime were unchanged.

## SHA-256

```
2bed0128bd524787416c1651106f05d2ccd25e601c1450680d4023caf9ef7730  emotionlab_ensemble.onnx
00cf03bf43652626a43d3481a2be0df5420b8f04db106aac60a365363c4e3652  t3.onnx
28c636f771dcb45aa4d417f81093e8ca374a520cd509bfb497fb83d1b95a2dbf  w16.onnx
0c74a3d8413fbfbf15ad8ac2594d1a625d3a5996fd9970902cb5571487f63867  w32.onnx
21642bd2e3f563a5ff4245f72ff8411c590e764ed8a301b9a9f8111ef551348d  yunet_2023mar_dynamic.onnx
```

## Licensing note

The EmotionLab weights are shared for research and education. They were trained on
FER2013 (ICML 2013 challenge data), whose terms also apply to them; check those terms
before any other use. The dataset CSV itself is never committed. The YuNet detector
keeps its MIT license (`../yunet/LICENSE`).
