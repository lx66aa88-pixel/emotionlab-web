// LIVE helpers ported from backend/services/frame_analysis.py and frontend live/session.js,
// plus the tracking window that keeps the camera loop fast (not part of the backend).
// Tracking is spatial continuity between frames, not identity recognition.
import type { Raster } from './raster.ts';

export const SMOOTHING_ALPHA = 0.45;
export const MIN_TRACK_IOU = 0.15;

// ---- Tracking window ---------------------------------------------------------------------
// While a face is followed, the next frame is searched only in a square around its last box,
// scaled so the face is about TRACK_FACE px tall: one small YuNet pass (~3 ms) instead of the
// full dual-scale scan (~45 ms at 640x480). The full scan still runs whenever the target is
// missing, on a click, and every RESCAN_MS so the other faces' boxes stay current.

/** Window side as a multiple of the face box's longer side (0.75 face of room each way). */
export const TRACK_WINDOW = 2.5;
/** Face size the window is scaled down to; YuNet needs about 28 px at its 0.9 threshold. */
export const TRACK_FACE = 64;
/** Full-frame rescan interval when the target was alone in the last full scan... */
export const RESCAN_MS = 2000;
/** ...and when other faces were in view (their boxes are drawn from that scan). */
export const RESCAN_CROWD_MS = 500;

export interface TrackWindow {
  /** Integer pixel bounds inside the image. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Size the window is resampled to before detection. */
  outWidth: number;
  outHeight: number;
}

/** Square around the normalized box, clipped to the image; null for an empty box. */
export function trackWindow(previous: readonly number[], width: number, height: number): TrackWindow | null {
  const [nx, ny, nw, nh] = previous;
  const size = Math.max(nw * width, nh * height);
  if (!(size > 0) || !Number.isFinite(nx + ny)) return null;
  const cx = (nx + nw / 2) * width;
  const cy = (ny + nh / 2) * height;
  const half = (TRACK_WINDOW * size) / 2;
  const x0 = Math.max(0, Math.floor(cx - half));
  const y0 = Math.max(0, Math.floor(cy - half));
  const x1 = Math.min(width, Math.ceil(cx + half));
  const y1 = Math.min(height, Math.ceil(cy + half));
  if (x1 <= x0 || y1 <= y0) return null;
  const scale = Math.min(1, TRACK_FACE / size);
  return {
    x: x0,
    y: y0,
    width: x1 - x0,
    height: y1 - y0,
    outWidth: Math.max(1, Math.round((x1 - x0) * scale)),
    outHeight: Math.max(1, Math.round((y1 - y0) * scale)),
  };
}

/** For each output pixel: first input index, tap count and weights (box filter, sum 1). */
function areaTaps(inSize: number, outSize: number) {
  const scale = inSize / outSize;
  const taps = Math.ceil(scale) + 1;
  const first = new Int32Array(outSize);
  const count = new Int32Array(outSize);
  const weights = new Float32Array(outSize * taps);
  for (let i = 0; i < outSize; i++) {
    const lo = i * scale;
    const hi = Math.min(inSize, (i + 1) * scale);
    const k0 = Math.floor(lo);
    const k1 = Math.min(inSize, Math.ceil(hi));
    first[i] = k0;
    count[i] = k1 - k0;
    for (let k = k0; k < k1; k++) weights[i * taps + k - k0] = (Math.min(k + 1, hi) - Math.max(k, lo)) / (hi - lo);
  }
  return { taps, first, count, weights };
}

/**
 * Area-average resample of the window to outWidth x outHeight (RGB or L). Live detection
 * only: unlike resizeLanczos it is not Pillow-exact, but it is several times faster.
 */
export function resizeWindow(image: Raster, win: TrackWindow): Raster {
  const C = image.channels;
  const { x, y, width: w, height: h, outWidth: ow, outHeight: oh } = win;
  const out = new Uint8Array(ow * oh * C);
  if (ow === w && oh === h) {
    for (let row = 0; row < h; row++) {
      const start = ((y + row) * image.width + x) * C;
      out.set(image.data.subarray(start, start + w * C), row * w * C);
    }
    return { width: ow, height: oh, channels: C, data: out };
  }
  const hx = areaTaps(w, ow);
  const hy = areaTaps(h, oh);
  const rows = new Float32Array(h * ow * C);
  for (let row = 0; row < h; row++) {
    const src = ((y + row) * image.width + x) * C;
    for (let i = 0; i < ow; i++) {
      const k0 = hx.first[i];
      const n = hx.count[i];
      for (let c = 0; c < C; c++) {
        let sum = 0;
        for (let k = 0; k < n; k++) sum += image.data[src + (k0 + k) * C + c] * hx.weights[i * hx.taps + k];
        rows[(row * ow + i) * C + c] = sum;
      }
    }
  }
  const stride = ow * C;
  for (let j = 0; j < oh; j++) {
    const k0 = hy.first[j];
    const n = hy.count[j];
    for (let i = 0; i < stride; i++) {
      let sum = 0;
      for (let k = 0; k < n; k++) sum += rows[(k0 + k) * stride + i] * hy.weights[j * hy.taps + k];
      out[j * stride + i] = Math.min(255, Math.max(0, Math.round(sum)));
    }
  }
  return { width: ow, height: oh, channels: C, data: out };
}

/**
 * True when a box found in the window reaches one of the window's inner edges (those that
 * are not the image border): the face may be cut off there, so its box cannot be trusted.
 */
export function cutByWindow(box: readonly number[], win: TrackWindow, width: number, height: number): boolean {
  const mx = win.width / win.outWidth; // one detector pixel, in image pixels
  const my = win.height / win.outHeight;
  const [bx, by, bw, bh] = box;
  return (
    (win.x > 0 && bx < win.x + mx) ||
    (win.y > 0 && by < win.y + my) ||
    (win.x + win.width < width && bx + bw > win.x + win.width - mx) ||
    (win.y + win.height < height && by + bh > win.y + win.height - my)
  );
}

export interface ScanState {
  /** The followed face was found in the last frame. */
  found: boolean;
  /** Time (ms) of the last full-frame scan. */
  scannedAt: number;
  /** That scan saw faces besides the target. */
  crowd: boolean;
}

/** Whether the next frame may search only around the target instead of the whole frame. */
export function shouldTrack(
  previous: readonly number[] | null,
  point: readonly [number, number] | null,
  state: ScanState,
  now: number,
): boolean {
  if (!previous || point || !state.found) return false;
  return now - state.scannedAt < (state.crowd ? RESCAN_CROWD_MS : RESCAN_MS);
}

export interface SceneFace {
  id: number;
  normalized: number[];
  score: number;
}

export interface Scene<F extends SceneFace = SceneFace> {
  faces: F[];
  selectedId: number | null;
}

/**
 * Faces to draw after a tracking frame: the target at its new place (keeping its id from
 * the last full scan), every other face where that scan saw it.
 */
export function withTrackedTarget<F extends SceneFace>(scene: Scene<F>, target: F): Scene<F> {
  const index = scene.faces.findIndex((f) => f.id === scene.selectedId);
  if (index >= 0) {
    const faces = scene.faces.slice();
    faces[index] = { ...target, id: scene.faces[index].id };
    return { faces, selectedId: scene.faces[index].id };
  }
  const id = scene.faces.reduce((top, f) => Math.max(top, f.id), 0) + 1;
  return { faces: [...scene.faces, { ...target, id }], selectedId: id };
}

export interface TrackCandidate {
  id: number;
  normalized: number[];
  score: number;
  area: number;
}

export function normalizedBox(box: readonly number[], width: number, height: number): number[] {
  const [x, y, w, h] = box;
  return [
    Math.max(0, Math.min(1, x / width)),
    Math.max(0, Math.min(1, y / height)),
    Math.max(1e-6, Math.min(1, w / width)),
    Math.max(1e-6, Math.min(1, h / height)),
  ];
}

export function overlap(a: readonly number[], b: readonly number[]): number {
  const x = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const y = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const intersection = x * y;
  return intersection / Math.max(1e-12, a[2] * a[3] + b[2] * b[3] - intersection);
}

function best<T>(items: T[], key: (item: T) => number): T | null {
  let winner: T | null = null;
  let top = -Infinity;
  for (const item of items) {
    const value = key(item);
    if (value > top) {
      top = value;
      winner = item;
    }
  }
  return winner;
}

/**
 * Explicit click wins (highest score among faces containing the point); otherwise keep
 * the previous target when IoU >= 0.15; otherwise, on a fresh start, the largest face.
 * A lost target is never silently replaced by another visible person.
 */
export function selectFace<T extends TrackCandidate>(
  faces: T[],
  previous: readonly number[] | null,
  point: readonly [number, number] | null,
): T | null {
  if (point) {
    const hits = faces.filter(
      (f) =>
        f.normalized[0] <= point[0] &&
        point[0] <= f.normalized[0] + f.normalized[2] &&
        f.normalized[1] <= point[1] &&
        point[1] <= f.normalized[1] + f.normalized[3],
    );
    return best(hits, (f) => f.score);
  }
  if (previous) {
    const candidate = best(faces, (f) => overlap(previous, f.normalized));
    return candidate && overlap(previous, candidate.normalized) >= MIN_TRACK_IOU ? candidate : null;
  }
  return best(faces, (f) => f.area);
}

/** Exponential moving average of probabilities, renormalised (alpha = 0.45). */
export function smooth(raw: readonly number[], previous: readonly number[] | null, alpha = SMOOTHING_ALPHA): number[] {
  const values = raw.map((p, i) => (previous ? alpha * p + (1 - alpha) * previous[i] : p));
  const sum = values.reduce((a, b) => a + b, 0);
  return values.map((v) => v / sum);
}

export function argmax(values: readonly number[]): number {
  let index = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[index]) index = i;
  return index;
}

/** Nearest-rank percentile (q in 0..1); 0 for no samples. Used by the ?debug=1 timing panel. */
export function percentile(values: readonly number[], q: number): number {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))];
}
