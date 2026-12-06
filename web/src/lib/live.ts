// LIVE helpers ported from backend/services/frame_analysis.py and frontend live/session.js.
// Tracking is spatial continuity between frames, not identity recognition.

export const SMOOTHING_ALPHA = 0.45;
export const MIN_TRACK_IOU = 0.15;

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
