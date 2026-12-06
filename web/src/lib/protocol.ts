// Messages between the page and the inference worker.
import type { FrameResult, PhotoResult } from './pipeline.ts';

export type WorkerRequest =
  | { type: 'init'; id: number; detectorUrl: string; classifierUrl: string; totalBytes: number }
  | { type: 'photo'; id: number; bitmap: ImageBitmap }
  | {
      type: 'frame';
      id: number;
      bitmap: ImageBitmap;
      previous: number[] | null;
      point: [number, number] | null;
      /** May search only around `previous` (see shouldTrack). */
      track: boolean;
    };

export type WorkerResponse =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready'; id: number; loadMs: number }
  | { type: 'photo'; id: number; result: PhotoResult; decodeMs: number }
  | { type: 'frame'; id: number; result: FrameResult }
  | { type: 'error'; id: number; message: string };
