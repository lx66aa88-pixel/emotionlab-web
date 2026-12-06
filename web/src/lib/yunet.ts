// YuNet 2023mar pre- and post-processing, mirroring OpenCV 4.11 FaceDetectorYN
// (modules/objdetect/src/face_detect.cpp) and cv::dnn::NMSBoxes, including their
// float32 arithmetic, so the browser finds the same boxes as the original backend.
import type { Raster } from './raster.ts';

export const STRIDES = [8, 16, 32] as const;
export const OUTPUT_NAMES = (['cls', 'obj', 'bbox', 'kps'] as const).flatMap((kind) =>
  STRIDES.map((s) => `${kind}_${s}`),
);
export const SCORE_THRESHOLD = 0.9;
export const NMS_THRESHOLD = 0.3;
export const TOP_K = 5000;

const f32 = Math.fround;

export interface DetectedFace {
  /** x, y, width, height in the detector input's pixels (top-left origin, unclipped). */
  box: [number, number, number, number];
  /** right eye, left eye, nose tip, right and left mouth corner: x0, y0, ..., x4, y4. */
  landmarks: number[];
  score: number;
}

export function paddedSize(n: number): number {
  return (Math.floor((n - 1) / 32) + 1) * 32;
}

/** BGR planar float32 blob [1,3,padH,padW], zero-padded right/bottom (OpenCV padWithDivisor). */
export function toBlob(rgb: Raster): { data: Float32Array; padWidth: number; padHeight: number } {
  if (rgb.channels !== 3) throw new Error('YuNet expects an RGB raster');
  const padWidth = paddedSize(rgb.width);
  const padHeight = paddedSize(rgb.height);
  const plane = padWidth * padHeight;
  const data = new Float32Array(3 * plane);
  for (let y = 0; y < rgb.height; y++) {
    for (let x = 0; x < rgb.width; x++) {
      const p = (y * rgb.width + x) * 3;
      const q = y * padWidth + x;
      data[q] = rgb.data[p + 2]; // B
      data[plane + q] = rgb.data[p + 1]; // G
      data[2 * plane + q] = rgb.data[p]; // R
    }
  }
  return { data, padWidth, padHeight };
}

/** Decode the twelve output tensors, then NMS when more than one face passes. */
export function decode(
  outputs: Record<string, Float32Array>,
  padWidth: number,
  padHeight: number,
  scoreThreshold = SCORE_THRESHOLD,
  nmsThreshold = NMS_THRESHOLD,
): DetectedFace[] {
  const threshold = f32(scoreThreshold);
  const faces: DetectedFace[] = [];
  for (const stride of STRIDES) {
    const cols = Math.trunc(padWidth / stride);
    const rows = Math.trunc(padHeight / stride);
    const cls = outputs[`cls_${stride}`];
    const obj = outputs[`obj_${stride}`];
    const bbox = outputs[`bbox_${stride}`];
    const kps = outputs[`kps_${stride}`];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const clsScore = Math.max(0, Math.min(1, cls[idx]));
        const objScore = Math.max(0, Math.min(1, obj[idx]));
        const score = f32(Math.sqrt(f32(clsScore * objScore)));
        if (score < threshold) continue;
        const cx = f32(f32(c + bbox[idx * 4]) * stride);
        const cy = f32(f32(r + bbox[idx * 4 + 1]) * stride);
        const w = f32(f32(Math.exp(bbox[idx * 4 + 2])) * stride);
        const h = f32(f32(Math.exp(bbox[idx * 4 + 3])) * stride);
        const landmarks: number[] = [];
        for (let n = 0; n < 5; n++) {
          landmarks.push(f32(f32(kps[idx * 10 + 2 * n] + c) * stride));
          landmarks.push(f32(f32(kps[idx * 10 + 2 * n + 1] + r) * stride));
        }
        faces.push({ box: [f32(cx - f32(w / 2)), f32(cy - f32(h / 2)), w, h], landmarks, score });
      }
    }
  }
  if (faces.length <= 1) return faces;
  // FaceDetectorYN runs NMS on integer rectangles (truncated toward zero).
  const rects = faces.map((f) => f.box.map(Math.trunc) as [number, number, number, number]);
  const keep = nmsBoxes(rects, faces.map((f) => f.score), scoreThreshold, nmsThreshold, TOP_K);
  return keep.map((i) => faces[i]);
}

/** Intersection over union, returned as float32 like cv::rectOverlap. */
export function rectOverlap(a: readonly number[], b: readonly number[]): number {
  const areaA = a[2] * a[3];
  const areaB = b[2] * b[3];
  if (areaA + areaB <= Number.EPSILON) return 1;
  const x = Math.max(a[0], b[0]);
  const y = Math.max(a[1], b[1]);
  const w = Math.min(a[0] + a[2], b[0] + b[2]) - x;
  const h = Math.min(a[1] + a[3], b[1] + b[3]) - y;
  const inter = w <= 0 || h <= 0 ? 0 : w * h;
  return f32(1 - f32(1 - inter / (areaA + areaB - inter)));
}

/** cv::dnn::NMSBoxes: keep scores > threshold, stable sort descending, greedy IoU <= nms. */
export function nmsBoxes(
  boxes: readonly (readonly number[])[],
  scores: readonly number[],
  scoreThreshold: number,
  nmsThreshold: number,
  topK = 0,
): number[] {
  const threshold = f32(scoreThreshold);
  const limit = f32(nmsThreshold);
  let order = scores
    .map((s, i) => [f32(s), i] as const)
    .filter(([s]) => s > threshold)
    .sort((a, b) => b[0] - a[0]);
  if (topK > 0 && topK < order.length) order = order.slice(0, topK);
  const kept: number[] = [];
  for (const [, i] of order) {
    if (kept.every((k) => rectOverlap(boxes[i], boxes[k]) <= limit)) kept.push(i);
  }
  return kept;
}
