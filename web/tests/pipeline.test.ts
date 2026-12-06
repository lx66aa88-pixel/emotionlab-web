// Compares the browser pipeline with reference output of the original Python backend
// (backend/services/face_detection.py: Pillow 11 + OpenCV 4.11 FaceDetectorYN) and the
// ONNX ensemble. Fixture images are PNG so every decoder sees the same pixels.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import pngjs from 'pngjs';
import * as ort from 'onnxruntime-web';
import { resizeLanczos, rgbaToRgb, toGray } from '../src/lib/raster.ts';
import type { Raster } from '../src/lib/raster.ts';
import { EmotionPipeline } from '../src/lib/pipeline.ts';
import { MODEL_FILES } from '../src/lib/models.ts';

interface RefFace {
  id: number;
  box: number[];
  score: number;
  crop_box: number[];
  padding: number[];
  input: string;
  probabilities: number[];
}
interface RefResize {
  mode: 'RGB' | 'L';
  width: number;
  height: number;
  data: string;
  gray: string | null;
  resized: { size: [number, number]; data: string }[];
}
interface Reference {
  photos: Record<string, { width: number; height: number; faces: RefFace[] }>;
  resize: RefResize[];
}

const fixtures = new URL('./fixtures/', import.meta.url);
const models = new URL('../../models/onnx/', import.meta.url);
const reference: Reference = JSON.parse(readFileSync(new URL('reference.json', fixtures), 'utf8'));
const bytes = (b64: string) => new Uint8Array(Buffer.from(b64, 'base64'));

function loadPng(name: string): Raster {
  const png = pngjs.PNG.sync.read(readFileSync(new URL(name, fixtures)));
  return rgbaToRgb(png.data, png.width, png.height);
}

function mismatches(a: Uint8Array, b: Uint8Array): number {
  assert.equal(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

test('RGB -> L matches Pillow convert("L") exactly', () => {
  for (const c of reference.resize.filter((r) => r.mode === 'RGB')) {
    const gray = toGray({ width: c.width, height: c.height, channels: 3, data: bytes(c.data) });
    assert.equal(mismatches(gray.data, bytes(c.gray!)), 0);
  }
});

test('LANCZOS resize matches Pillow exactly (RGB and L, up and down)', () => {
  for (const c of reference.resize) {
    const src: Raster = { width: c.width, height: c.height, channels: c.mode === 'RGB' ? 3 : 1, data: bytes(c.data) };
    for (const { size, data } of c.resized) {
      const out = resizeLanczos(src, size[0], size[1]);
      assert.equal(mismatches(out.data, bytes(data)), 0, `${c.mode} ${c.width}x${c.height} -> ${size}`);
    }
  }
});

test('photo pipeline reproduces the backend: boxes, crops, 48x48 inputs, probabilities', async () => {
  ort.env.wasm.numThreads = 1;
  const pipeline = await EmotionPipeline.create(
    ort,
    readFileSync(new URL('yunet_2023mar_dynamic.onnx', models)),
    readFileSync(new URL('emotionlab_ensemble.onnx', models)),
  );
  for (const [name, expected] of Object.entries(reference.photos)) {
    const result = await pipeline.analyzePhoto(loadPng(name));
    assert.equal(result.width, expected.width);
    assert.equal(result.faces.length, expected.faces.length, `${name}: face count`);
    result.faces.forEach((face, i) => {
      const ref = expected.faces[i];
      const label = `${name} face ${ref.id}`;
      face.box.forEach((v, k) => assert.ok(Math.abs(v - ref.box[k]) < 0.01, `${label}: box ${face.box} vs ${ref.box}`));
      assert.ok(Math.abs(face.score - ref.score) < 1e-4, `${label}: score`);
      assert.deepEqual([face.crop.left, face.crop.top, face.crop.side, face.crop.side], ref.crop_box, `${label}: crop`);
      assert.deepEqual(face.crop.padding, ref.padding, `${label}: padding`);
      assert.equal(mismatches(face.input.data, bytes(ref.input)), 0, `${label}: 48x48 pixels`);
      const diff = Math.max(...result.probabilities[i].map((p, k) => Math.abs(p - ref.probabilities[k])));
      assert.ok(diff < 1e-5, `${label}: probability diff ${diff}`);
    });
  }
});

test('model sizes used for download progress match the manifest and the files', () => {
  const manifest = JSON.parse(readFileSync(new URL('manifest.json', models), 'utf8'));
  for (const { name, bytes } of Object.values(MODEL_FILES)) {
    assert.equal(manifest.files[name].bytes, bytes, `${name} in manifest.json`);
    assert.equal(readFileSync(new URL(name, models)).length, bytes, `${name} on disk`);
  }
});
