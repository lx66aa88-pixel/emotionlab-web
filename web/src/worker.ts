// Inference worker: owns ONNX Runtime and both models, so detection, cropping and the
// six-view ensemble never block the page. Nothing leaves this browser tab.
import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { EmotionPipeline } from './lib/pipeline.ts';
import { rgbaToRgb } from './lib/raster.ts';
import type { Raster } from './lib/raster.ts';
import type { WorkerRequest, WorkerResponse } from './lib/protocol.ts';

ort.env.wasm.wasmPaths = { wasm: wasmUrl };
// Single-threaded WASM works on any static host (no cross-origin isolation headers).
ort.env.wasm.numThreads = 1;

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(message: WorkerResponse): void;
};

let pipeline: EmotionPipeline | null = null;
let canvas: OffscreenCanvas | null = null;

async function fetchModels(urls: string[]): Promise<Uint8Array[]> {
  const responses = await Promise.all(urls.map((url) => fetch(url)));
  responses.forEach((r, i) => {
    if (!r.ok) throw new Error(`model ${urls[i]}: HTTP ${r.status}`);
  });
  const total = responses.reduce((sum, r) => sum + Number(r.headers.get('content-length') ?? 0), 0);
  let loaded = 0;
  return Promise.all(
    responses.map(async (response) => {
      const reader = response.body!.getReader();
      const chunks: Uint8Array[] = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        scope.postMessage({ type: 'progress', loaded, total });
      }
      const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
      let offset = 0;
      for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.length;
      }
      return out;
    }),
  );
}

function rasterOf(bitmap: ImageBitmap): Raster {
  const { width, height } = bitmap;
  if (!canvas || canvas.width !== width || canvas.height !== height) canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return rgbaToRgb(context.getImageData(0, 0, width, height).data, width, height);
}

scope.onmessage = async ({ data: request }) => {
  try {
    if (request.type === 'init') {
      const started = performance.now();
      const [detector, classifier] = await fetchModels([request.detectorUrl, request.classifierUrl]);
      pipeline = await EmotionPipeline.create(ort, detector, classifier);
      // Warm both sessions so the first real photo is not slower than the rest.
      await pipeline.analyzePhoto({ width: 64, height: 64, channels: 3, data: new Uint8Array(64 * 64 * 3) });
      await pipeline.classify([{ width: 48, height: 48, channels: 1, data: new Uint8Array(48 * 48) }]);
      scope.postMessage({ type: 'ready', id: request.id, loadMs: performance.now() - started });
      return;
    }
    if (!pipeline) throw new Error('models are not loaded yet');
    if (request.type === 'photo') {
      const started = performance.now();
      const image = rasterOf(request.bitmap);
      const decodeMs = performance.now() - started;
      scope.postMessage({ type: 'photo', id: request.id, result: await pipeline.analyzePhoto(image), decodeMs });
    } else {
      const result = await pipeline.analyzeFrame(rasterOf(request.bitmap), request.previous, request.point);
      scope.postMessage({ type: 'frame', id: request.id, result });
    }
  } catch (error) {
    if ('bitmap' in request) request.bitmap.close();
    scope.postMessage({ type: 'error', id: request.id, message: error instanceof Error ? error.message : String(error) });
  }
};
