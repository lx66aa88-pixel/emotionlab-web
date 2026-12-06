// Page-side handle on the inference worker: one promise per request.
import type { FrameResult, PhotoResult } from './lib/pipeline.ts';
import type { WorkerRequest, WorkerResponse } from './lib/protocol.ts';
import { MODEL_BYTES, MODEL_FILES } from './lib/models.ts';

type Pending = { resolve: (value: WorkerResponse) => void; reject: (error: Error) => void };
type Listener = (state: EngineState) => void;

export type EngineState =
  | { status: 'loading'; loaded: number; total: number }
  | { status: 'ready'; loadMs: number }
  | { status: 'failed'; message: string };

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

export class Engine {
  state: EngineState = { status: 'loading', loaded: 0, total: MODEL_BYTES };
  private readonly worker: Worker;
  private readonly pending = new Map<number, Pending>();
  private readonly listeners = new Set<Listener>();
  private sequence = 0;

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
      if (data.type === 'progress') {
        this.update({ status: 'loading', loaded: data.loaded, total: data.total });
        return;
      }
      const pending = this.pending.get(data.id);
      this.pending.delete(data.id);
      if (data.type === 'error') pending?.reject(new Error(data.message));
      else pending?.resolve(data);
    };
    this.worker.onerror = (event) => this.update({ status: 'failed', message: event.message || 'worker error' });
    const model = (name: string) => new URL(`models/${name}`, document.baseURI).href;
    this.send({
      type: 'init',
      detectorUrl: model(MODEL_FILES.detector.name),
      classifierUrl: model(MODEL_FILES.classifier.name),
      totalBytes: MODEL_BYTES,
    })
      .then((r) => r.type === 'ready' && this.update({ status: 'ready', loadMs: r.loadMs }))
      .catch((e: Error) => this.update({ status: 'failed', message: e.message }));
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    listener(this.state);
    return () => this.listeners.delete(listener);
  }

  private update(state: EngineState) {
    this.state = state;
    this.listeners.forEach((l) => l(state));
  }

  private send(request: DistributiveOmit<WorkerRequest, 'id'>, transfer: Transferable[] = []): Promise<WorkerResponse> {
    const id = ++this.sequence;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...request, id }, transfer);
    });
  }

  async analyzePhoto(bitmap: ImageBitmap): Promise<{ result: PhotoResult; decodeMs: number }> {
    const r = await this.send({ type: 'photo', bitmap }, [bitmap]);
    if (r.type !== 'photo') throw new Error('unexpected reply');
    return { result: r.result, decodeMs: r.decodeMs };
  }

  async analyzeFrame(
    bitmap: ImageBitmap,
    previous: number[] | null,
    point: [number, number] | null,
    track: boolean,
  ): Promise<FrameResult> {
    const r = await this.send({ type: 'frame', bitmap, previous, point, track }, [bitmap]);
    if (r.type !== 'frame') throw new Error('unexpected reply');
    return r.result;
  }
}

let shared: Engine | null = null;
export const getEngine = () => (shared ??= new Engine());
