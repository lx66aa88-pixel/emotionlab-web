// Model files the web app downloads, with their exact sizes (models/onnx/manifest.json).
// Static hosts such as GitHub Pages serve them gzip-compressed, so Content-Length is the
// compressed size while the stream yields decompressed bytes; progress uses these instead.
export const MODEL_FILES = {
  detector: { name: 'yunet_2023mar_dynamic.onnx', bytes: 229_746 },
  classifier: { name: 'emotionlab_ensemble.onnx', bytes: 16_847_091 },
} as const;

export const MODEL_BYTES = MODEL_FILES.detector.bytes + MODEL_FILES.classifier.bytes;
