# Test fixtures

| File | Source | Notes |
| --- | --- | --- |
| `astronaut.png` | NASA portrait of Eileen Collins, as distributed with scikit-image (`skimage.data.astronaut`) | Public domain |
| `crew.png` | NASA STS-135 official crew portrait (11 Feb 2011), resized to 1280×1024 with Pillow LANCZOS | NASA media; no endorsement implied |
| `edge.png` | Crop of `astronaut.png` with the face at the image border | Exercises edge-replicated padding |
| `no-face.png` | Generated empty scene | No-face path |
| `reference.json` | Output of the original backend (`backend/services/face_detection.py`, Pillow 11, OpenCV 4.11.0 FaceDetectorYN) and the ONNX ensemble on the four images above, plus Pillow LANCZOS / `convert("L")` results on seeded random images | Generated 2026-12-06 |

The images are PNG so that every decoder yields the same pixels; JPEG decoders differ slightly.
No FER2013 data is stored here.
