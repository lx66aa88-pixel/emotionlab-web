// Pixel operations that reproduce the original Python backend (Pillow 11) exactly:
// RGB -> L conversion, LANCZOS resampling with Pillow's fixed-point arithmetic, and the
// "square-edge-v1" face crop. Pure functions over typed arrays, so they run in a Web
// Worker, in the browser main thread or in Node tests alike.

/** Interleaved 8-bit image. channels is 1 (grayscale, Pillow mode L) or 3 (RGB). */
export interface Raster {
  width: number;
  height: number;
  channels: 1 | 3;
  data: Uint8Array;
}

export function rgbaToRgb(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): Raster {
  // Transparent pixels are composited over white, as the backend did for RGBA uploads.
  const data = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; j < data.length; i += 4, j += 3) {
    const a = rgba[i + 3];
    if (a === 255) {
      data[j] = rgba[i];
      data[j + 1] = rgba[i + 1];
      data[j + 2] = rgba[i + 2];
    } else {
      for (let c = 0; c < 3; c++) data[j + c] = Math.round((rgba[i + c] * a + 255 * (255 - a)) / 255);
    }
  }
  return { width, height, channels: 3, data };
}

/** Pillow RGB -> L: ITU-R 601-2 luma, (R*19595 + G*38470 + B*7471 + 0x8000) >> 16. */
export function toGray(image: Raster): Raster {
  if (image.channels === 1) return image;
  const { width, height, data: src } = image;
  const data = new Uint8Array(width * height);
  for (let i = 0, j = 0; i < data.length; i++, j += 3) {
    data[i] = (src[j] * 19595 + src[j + 1] * 38470 + src[j + 2] * 7471 + 0x8000) >> 16;
  }
  return { width, height, channels: 1, data };
}

// ---- Pillow LANCZOS (libImaging/Resample.c) ---------------------------------------------

const PRECISION_BITS = 32 - 8 - 2;
const ONE = 2 ** PRECISION_BITS;
const HALF = 2 ** (PRECISION_BITS - 1);
const MAX_SUM = 2 ** (PRECISION_BITS + 8);

function sinc(x: number): number {
  if (x === 0) return 1;
  const px = x * Math.PI;
  return Math.sin(px) / px;
}

function lanczos(x: number): number {
  return -3 <= x && x < 3 ? sinc(x) * sinc(x / 3) : 0;
}

interface Coefficients {
  ksize: number;
  bounds: Int32Array; // [xmin, count] per output pixel
  weights: Int32Array; // fixed-point, PRECISION_BITS fractional bits
}

function precomputeCoefficients(inSize: number, outSize: number): Coefficients {
  const scale = inSize / outSize;
  const filterscale = scale < 1 ? 1 : scale;
  const support = 3 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const weights = new Int32Array(outSize * ksize);
  const k = new Float64Array(ksize);
  const ss = 1 / filterscale;
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = lanczos((x + xmin - center + 0.5) * ss);
      k[x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) {
      const w = ww !== 0 ? k[x] / ww : k[x];
      weights[xx * ksize + x] = w < 0 ? Math.trunc(-0.5 + w * ONE) : Math.trunc(0.5 + w * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, bounds, weights };
}

function clip8(sum: number): number {
  if (sum >= MAX_SUM) return 255;
  if (sum <= 0) return 0;
  return Math.floor(sum / ONE);
}

function resampleHorizontal(src: Raster, outWidth: number, firstRow: number, rows: number, c: Coefficients): Raster {
  const C = src.channels;
  const data = new Uint8Array(outWidth * rows * C);
  const { ksize, bounds, weights } = c;
  for (let yy = 0; yy < rows; yy++) {
    const rowIn = (yy + firstRow) * src.width * C;
    const rowOut = yy * outWidth * C;
    for (let xx = 0; xx < outWidth; xx++) {
      const xmin = bounds[xx * 2];
      const count = bounds[xx * 2 + 1];
      const k = xx * ksize;
      for (let ch = 0; ch < C; ch++) {
        let sum = HALF;
        let p = rowIn + xmin * C + ch;
        for (let x = 0; x < count; x++, p += C) sum += src.data[p] * weights[k + x];
        data[rowOut + xx * C + ch] = clip8(sum);
      }
    }
  }
  return { width: outWidth, height: rows, channels: src.channels, data };
}

function resampleVertical(src: Raster, outHeight: number, c: Coefficients, rowShift: number): Raster {
  const C = src.channels;
  const stride = src.width * C;
  const data = new Uint8Array(stride * outHeight);
  const { ksize, bounds, weights } = c;
  for (let yy = 0; yy < outHeight; yy++) {
    const ymin = bounds[yy * 2] - rowShift;
    const count = bounds[yy * 2 + 1];
    const k = yy * ksize;
    for (let i = 0; i < stride; i++) {
      let sum = HALF;
      let p = ymin * stride + i;
      for (let y = 0; y < count; y++, p += stride) sum += src.data[p] * weights[k + y];
      data[yy * stride + i] = clip8(sum);
    }
  }
  return { width: src.width, height: outHeight, channels: src.channels, data };
}

/** Image.resize((width, height), Image.Resampling.LANCZOS), bit-exact with Pillow. */
export function resizeLanczos(src: Raster, width: number, height: number): Raster {
  if (width === src.width && height === src.height) {
    return { ...src, data: src.data.slice() };
  }
  const horizontal = precomputeCoefficients(src.width, width);
  const vertical = precomputeCoefficients(src.height, height);
  // Like Pillow, the horizontal pass only covers the source rows the vertical pass reads.
  const firstRow = vertical.bounds[0];
  const lastRow = vertical.bounds[height * 2 - 2] + vertical.bounds[height * 2 - 1];
  let image = src;
  let rowShift = 0;
  if (width !== src.width) {
    image = resampleHorizontal(src, width, firstRow, lastRow - firstRow, horizontal);
    rowShift = firstRow;
  }
  if (height !== src.height) image = resampleVertical(image, height, vertical, rowShift);
  return image;
}

// ---- Face crop ("square-edge-v1" in backend/services/face_detection.py) -----------------

export const CROP_MARGIN = 1.25;
export const MAX_CROP_PIXELS = 40_000_000;

export interface SquareCrop {
  left: number;
  top: number;
  side: number;
  padding: [number, number, number, number]; // left, top, right, bottom (edge replicated)
}

/** Square around the unclipped detector box; null when the box is unusable. */
export function squareCrop(box: readonly number[], width: number, height: number): SquareCrop | null {
  const [x, y, w, h] = box;
  if (![x, y, w, h].every(Number.isFinite) || Math.min(w, h) <= 0) return null;
  const side = Math.ceil(Math.max(w, h) * CROP_MARGIN);
  if (side > 2 * Math.max(width, height) || side * side > MAX_CROP_PIXELS) return null;
  const left = Math.floor(x + w / 2 - side / 2);
  const top = Math.floor(y + h / 2 - side / 2);
  const x0 = Math.max(0, left);
  const y0 = Math.max(0, top);
  const x1 = Math.min(width, left + side);
  const y1 = Math.min(height, top + side);
  if (x1 <= x0 || y1 <= y0) return null;
  return { left, top, side, padding: [x0 - left, y0 - top, left + side - x1, top + side - y1] };
}

/** Crop the square (edge-replicated outside the image), convert to L, resize to size x size. */
export function faceInput(image: Raster, crop: SquareCrop, size = 48): Raster {
  const { left, top, side } = crop;
  const x0 = Math.max(0, left);
  const y0 = Math.max(0, top);
  const x1 = Math.min(image.width, left + side) - 1;
  const y1 = Math.min(image.height, top + side) - 1;
  const C = image.channels;
  const square = new Uint8Array(side * side * C);
  for (let sy = 0; sy < side; sy++) {
    const yIn = Math.min(y1, Math.max(y0, top + sy));
    for (let sx = 0; sx < side; sx++) {
      const xIn = Math.min(x1, Math.max(x0, left + sx));
      const p = (yIn * image.width + xIn) * C;
      const q = (sy * side + sx) * C;
      for (let ch = 0; ch < C; ch++) square[q + ch] = image.data[p + ch];
    }
  }
  return resizeLanczos(toGray({ width: side, height: side, channels: C, data: square }), size, size);
}

// ---- LIVE quality gate (backend/services/frame_analysis.py) -----------------------------

/** cv2.Laplacian(ksize=1, CV_64F, BORDER_REFLECT_101) variance and gray standard deviation. */
export function quality(gray: Raster): { sharpness: number; contrast: number } {
  const { width: w, height: h, data } = gray;
  const at = (x: number, y: number) => {
    const xr = x < 0 ? -x : x >= w ? 2 * w - 2 - x : x;
    const yr = y < 0 ? -y : y >= h ? 2 * h - 2 - y : y;
    return data[yr * w + xr];
  };
  let lapSum = 0;
  let lapSq = 0;
  let sum = 0;
  let sq = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = data[y * w + x];
      const lap = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * v;
      lapSum += lap;
      lapSq += lap * lap;
      sum += v;
      sq += v * v;
    }
  }
  const n = w * h;
  const lapMean = lapSum / n;
  const mean = sum / n;
  return {
    sharpness: lapSq / n - lapMean * lapMean,
    contrast: Math.sqrt(Math.max(0, sq / n - mean * mean)),
  };
}

/** Python's round(): halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
