// LIVE tracking window: pure helpers, then the pipeline with the real models on synthetic
// frames (the astronaut fixture pasted onto a flat background).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import pngjs from 'pngjs';
import * as ort from 'onnxruntime-web';
import { resizeLanczos, rgbaToRgb } from '../src/lib/raster.ts';
import type { Raster } from '../src/lib/raster.ts';
import { EmotionPipeline } from '../src/lib/pipeline.ts';
import type { FrameResult } from '../src/lib/pipeline.ts';
import {
  cutByWindow,
  overlap,
  RESCAN_CROWD_MS,
  RESCAN_MS,
  resizeWindow,
  shouldTrack,
  TRACK_FACE,
  TRACK_WINDOW,
  trackWindow,
  withTrackedTarget,
} from '../src/lib/live.ts';

const fixtures = new URL('./fixtures/', import.meta.url);
const models = new URL('../../models/onnx/', import.meta.url);

// ---- Pure helpers ---------------------------------------------------------------------------

test('trackWindow: square of TRACK_WINDOW x the face, centred, scaled to TRACK_FACE', () => {
  // 100x120 px face at (270, 180) in a 640x480 frame
  const win = trackWindow([270 / 640, 180 / 480, 100 / 640, 120 / 480], 640, 480)!;
  const side = TRACK_WINDOW * 120;
  assert.equal(win.x, Math.floor(320 - side / 2));
  assert.equal(win.y, Math.floor(240 - side / 2));
  assert.equal(win.width, Math.ceil(320 + side / 2) - win.x);
  assert.equal(win.height, Math.ceil(240 + side / 2) - win.y);
  assert.equal(win.outWidth, Math.round(win.width * (TRACK_FACE / 120)));
  assert.equal(win.outHeight, Math.round(win.height * (TRACK_FACE / 120)));
});

test('trackWindow: clipped at the image border, never upscaled, null for an empty box', () => {
  const corner = trackWindow([0, 0, 60 / 640, 50 / 480], 640, 480)!;
  assert.equal(corner.x, 0);
  assert.equal(corner.y, 0);
  assert.equal(corner.width, Math.ceil(30 + (TRACK_WINDOW * 60) / 2));
  // a 60 px face is already close to TRACK_FACE: below it, the window keeps full resolution
  const small = trackWindow([0.5, 0.5, 40 / 640, 40 / 480], 640, 480)!;
  assert.equal(small.outWidth, small.width);
  assert.equal(small.outHeight, small.height);
  assert.equal(trackWindow([0.2, 0.2, 0, 0], 640, 480), null);
});

const raster = (width: number, height: number, channels: 1 | 3, at: (x: number, y: number, c: number) => number): Raster => {
  const data = new Uint8Array(width * height * channels);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < channels; c++) data[(y * width + x) * channels + c] = at(x, y, c);
  return { width, height, channels, data };
};

test('resizeWindow: copies the window at scale 1', () => {
  const image = raster(9, 7, 3, (x, y, c) => x * 20 + y * 3 + c);
  const out = resizeWindow(image, { x: 2, y: 1, width: 5, height: 4, outWidth: 5, outHeight: 4 });
  assert.deepEqual(out, raster(5, 4, 3, (x, y, c) => (x + 2) * 20 + (y + 1) * 3 + c));
});

test('resizeWindow: averages whole blocks for integer factors (RGB and L)', () => {
  const image = raster(8, 6, 3, (x, y, c) => (x * 31 + y * 17 + c * 50) % 256);
  const out = resizeWindow(image, { x: 2, y: 2, width: 6, height: 4, outWidth: 3, outHeight: 2 });
  const expected = raster(3, 2, 3, (x, y, c) => {
    let sum = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) sum += image.data[((2 + 2 * y + dy) * 8 + 2 + 2 * x + dx) * 3 + c];
    return Math.round(sum / 4);
  });
  assert.deepEqual(out, expected);
  const gray = raster(6, 6, 1, (x, y) => x * 40 + y);
  const g = resizeWindow(gray, { x: 0, y: 0, width: 6, height: 6, outWidth: 2, outHeight: 2 });
  assert.deepEqual(Array.from(g.data), [Math.round(40 + 1), Math.round(160 + 1), Math.round(40 + 4), Math.round(160 + 4)]);
});

test('resizeWindow: fractional factors keep flat areas flat and gradients ordered', () => {
  const flat = resizeWindow(raster(17, 13, 3, () => 123), { x: 1, y: 2, width: 15, height: 11, outWidth: 4, outHeight: 3 });
  assert.ok(flat.data.every((v) => v === 123));
  const ramp = resizeWindow(raster(100, 10, 1, (x) => x * 2), { x: 0, y: 0, width: 100, height: 10, outWidth: 7, outHeight: 3 });
  for (let i = 1; i < 7; i++) assert.ok(ramp.data[i] > ramp.data[i - 1]);
  // first output pixel: columns 0..13 in full plus 2/7 of column 14 -> (182 + 8) / (100 / 7) = 13.3
  assert.equal(ramp.data[0], 13);
});

test('cutByWindow: only inner window edges count', () => {
  const win = { x: 100, y: 50, width: 200, height: 200, outWidth: 100, outHeight: 100 };
  assert.equal(cutByWindow([150, 100, 80, 100], win, 640, 480), false);
  assert.equal(cutByWindow([100.5, 100, 80, 100], win, 640, 480), true); // touches the left edge
  assert.equal(cutByWindow([150, 100, 80, 149], win, 640, 480), true); // reaches the bottom edge
  const atBorder = { x: 0, y: 0, width: 200, height: 200, outWidth: 200, outHeight: 200 };
  assert.equal(cutByWindow([-10, -5, 80, 100], atBorder, 640, 480), false); // image border, not the window's
});

test('shouldTrack: needs a target found last frame, no click, and a recent full scan', () => {
  const box = [0.4, 0.3, 0.2, 0.25];
  const state = { found: true, scannedAt: 1000, crowd: false };
  assert.equal(shouldTrack(box, null, state, 1100), true);
  assert.equal(shouldTrack(null, null, state, 1100), false);
  assert.equal(shouldTrack(box, [0.5, 0.5], state, 1100), false);
  assert.equal(shouldTrack(box, null, { ...state, found: false }, 1100), false);
  assert.equal(shouldTrack(box, null, state, 1000 + RESCAN_MS), false);
  assert.equal(shouldTrack(box, null, { ...state, crowd: true }, 1000 + RESCAN_CROWD_MS - 1), true);
  assert.equal(shouldTrack(box, null, { ...state, crowd: true }, 1000 + RESCAN_CROWD_MS), false);
});

test('withTrackedTarget: moves the target, keeps its id and the other faces', () => {
  const scene = {
    faces: [
      { id: 1, normalized: [0.1, 0.2, 0.2, 0.3], score: 0.93 },
      { id: 2, normalized: [0.6, 0.2, 0.15, 0.2], score: 0.92 },
    ],
    selectedId: 2,
  };
  const target = { id: 1, normalized: [0.62, 0.21, 0.15, 0.2], score: 0.94 };
  assert.deepEqual(withTrackedTarget(scene, target), {
    faces: [scene.faces[0], { id: 2, normalized: [0.62, 0.21, 0.15, 0.2], score: 0.94 }],
    selectedId: 2,
  });
  assert.deepEqual(scene.faces[1].normalized, [0.6, 0.2, 0.15, 0.2]); // input untouched
  const unselected = withTrackedTarget({ faces: scene.faces, selectedId: null }, target);
  assert.equal(unselected.selectedId, 3);
  assert.equal(unselected.faces.length, 3);
});

// ---- Pipeline with the real models -----------------------------------------------------------

const png = pngjs.PNG.sync.read(readFileSync(new URL('astronaut.png', fixtures)));
const astronaut = rgbaToRgb(png.data, png.width, png.height);
const scaled = new Map<number, Raster>();

/** 640x480 grey frame with the astronaut portrait pasted at the given size and offsets. */
function frame(...placements: [size: number, x: number, y: number][]): Raster {
  const W = 640;
  const H = 480;
  const out: Raster = { width: W, height: H, channels: 3, data: new Uint8Array(W * H * 3).fill(90) };
  for (const [size, ox, oy] of placements) {
    if (!scaled.has(size)) scaled.set(size, resizeLanczos(astronaut, size, size));
    const src = scaled.get(size)!;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const fx = x + ox;
        const fy = y + oy;
        if (fx < 0 || fy < 0 || fx >= W || fy >= H) continue;
        for (let c = 0; c < 3; c++) out.data[(fy * W + fx) * 3 + c] = src.data[(y * size + x) * 3 + c];
      }
    }
  }
  return out;
}

let shared: Promise<EmotionPipeline> | null = null;
function pipeline() {
  ort.env.wasm.numThreads = 1;
  return (shared ??= EmotionPipeline.create(
    ort,
    readFileSync(new URL('yunet_2023mar_dynamic.onnx', models)),
    readFileSync(new URL('emotionlab_ensemble.onnx', models)),
  ));
}

function assertSameReading(tracked: FrameResult, full: FrameResult, label: string) {
  assert.equal(tracked.scan, 'track', `${label}: searched only the window`);
  assert.equal(tracked.faces.length, 1, `${label}: one face reported`);
  assert.equal(tracked.status, full.status, `${label}: status`);
  const iou = overlap(tracked.selectedBox!, full.selectedBox!);
  assert.ok(iou > 0.75, `${label}: box IoU with the full scan ${iou}`);
  if (full.probabilities) {
    const diff = Math.max(...tracked.probabilities!.map((p, i) => Math.abs(p - full.probabilities![i])));
    assert.ok(diff < 0.02, `${label}: probability difference ${diff}`);
  }
}

test('tracking window follows a moving face and reads it like the full scan', async () => {
  const p = await pipeline();
  for (const size of [360, 540, 900]) {
    let previous: number[] | null = null;
    for (let k = 0; k < 6; k++) {
      const image = frame([size, Math.round(320 - size * 0.55) + (k - 3) * 15, Math.round(240 - size * 0.3) + (k % 2) * 6]);
      const full = await p.analyzeFrame(image, previous, null, false);
      assert.equal(full.scan, 'full');
      assert.equal(full.status, 'ok', `size ${size} frame ${k}`);
      if (previous) assertSameReading(await p.analyzeFrame(image, previous, null, true), full, `size ${size} frame ${k}`);
      previous = full.selectedBox;
    }
  }
});

test('tracking window: falls back to the full scan when the target is gone or jumped away', async () => {
  const p = await pipeline();
  const before = await p.analyzeFrame(frame([540, 40, 40]), null, null, false);
  const previous = before.selectedBox!;
  // nobody left in view: same answer as without tracking
  const gone = await p.analyzeFrame(frame(), previous, null, true);
  assert.equal(gone.scan, 'full');
  assert.equal(gone.status, 'no_face');
  // the face jumped far outside the window: the full scan sees it but it is not the target
  const jumped = frame([300, 330, 160]);
  const tracked = await p.analyzeFrame(jumped, previous, null, true);
  const untracked = await p.analyzeFrame(jumped, previous, null, false);
  assert.equal(tracked.scan, 'full');
  assert.equal(tracked.status, untracked.status);
  assert.equal(tracked.status, 'target_lost');
  assert.deepEqual(tracked.faces, untracked.faces);
});

test('tracking window keeps the chosen one of two faces; a click always scans the full frame', async () => {
  const p = await pipeline();
  const image = frame([420, -20, 60], [300, 380, 120]);
  const full = await p.analyzeFrame(image, null, null, false);
  assert.equal(full.faces.length, 2);
  const right = full.faces.find((f) => f.normalized[0] > 0.5)!;
  const left = full.faces.find((f) => f.normalized[0] < 0.5)!;
  assert.equal(full.selectedId, left.id); // largest face first

  const tracked = await p.analyzeFrame(image, right.normalized, null, true);
  assert.equal(tracked.scan, 'track');
  assert.ok(overlap(tracked.selectedBox!, right.normalized) > 0.75);
  assert.ok(overlap(tracked.selectedBox!, left.normalized) === 0);

  const [lx, ly, lw, lh] = left.normalized;
  const clicked = await p.analyzeFrame(image, right.normalized, [lx + lw / 2, ly + lh / 2], true);
  assert.equal(clicked.scan, 'full');
  assert.equal(clicked.faces.length, 2);
  assert.equal(clicked.selectedId, left.id);
});
