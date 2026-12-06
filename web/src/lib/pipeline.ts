// Detection -> crop -> classification, as in the original backend's PHOTO and LIVE paths.
// The ONNX Runtime module is passed in, so the same code runs in a Web Worker
// (onnxruntime-web) and in Node tests.
import type { InferenceSession, Tensor } from 'onnxruntime-web';
import { faceInput, quality, resizeLanczos, roundHalfEven, squareCrop } from './raster.ts';
import type { Raster, SquareCrop } from './raster.ts';
import { decode, nmsBoxes, NMS_THRESHOLD, OUTPUT_NAMES, SCORE_THRESHOLD, toBlob } from './yunet.ts';
import type { DetectedFace } from './yunet.ts';
import { normalizedBox, selectFace } from './live.ts';

export interface OrtModule {
  InferenceSession: typeof InferenceSession;
  Tensor: typeof Tensor;
}

/** Long edges the photo is detected at; results from both are merged (backend T5.2). */
export const DETECTION_EDGES = [960, 320] as const;
export const MAX_FACES = 32;
/** LIVE display gate: Laplacian variance >= 12 and gray std >= 8 on the 48x48 input. */
export const MIN_SHARPNESS = 12;
export const MIN_CONTRAST = 8;

export interface Face {
  id: number;
  /** x, y, width, height in source-image pixels, unclipped. */
  box: [number, number, number, number];
  landmarks: number[];
  score: number;
  crop: SquareCrop;
  /** 48x48 grayscale model input. */
  input: Raster;
}

export interface Detection {
  faces: Face[];
  tooMany: boolean;
  detectMs: number;
}

export interface PhotoResult extends Detection {
  width: number;
  height: number;
  probabilities: number[][];
  classifyMs: number;
}

export type FrameStatus = 'ok' | 'no_face' | 'target_lost' | 'low_quality' | 'too_many';

export interface FrameResult {
  status: FrameStatus;
  width: number;
  height: number;
  faces: { id: number; normalized: number[]; score: number }[];
  selectedId: number | null;
  selectedBox: number[] | null;
  input: Raster | null;
  quality: { sharpness: number; contrast: number } | null;
  probabilities: number[] | null;
  detectMs: number;
  classifyMs: number;
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

export class EmotionPipeline {
  readonly ort: OrtModule;
  readonly detector: InferenceSession;
  readonly classifier: InferenceSession;

  constructor(ort: OrtModule, detector: InferenceSession, classifier: InferenceSession) {
    this.ort = ort;
    this.detector = detector;
    this.classifier = classifier;
  }

  static async create(
    ort: OrtModule,
    detectorModel: string | Uint8Array,
    classifierModel: string | Uint8Array,
    options: InferenceSession.SessionOptions = {},
  ): Promise<EmotionPipeline> {
    const open = (model: string | Uint8Array) =>
      typeof model === 'string'
        ? ort.InferenceSession.create(model, options)
        : ort.InferenceSession.create(model, options);
    const [detector, classifier] = await Promise.all([open(detectorModel), open(classifierModel)]);
    return new EmotionPipeline(ort, detector, classifier);
  }

  /** One YuNet pass on an RGB raster, coordinates in that raster's pixels. */
  async detectOnce(rgb: Raster): Promise<DetectedFace[]> {
    const { data, padWidth, padHeight } = toBlob(rgb);
    const input = new this.ort.Tensor('float32', data, [1, 3, padHeight, padWidth]);
    const out = await this.detector.run({ [this.detector.inputNames[0]]: input });
    const arrays: Record<string, Float32Array> = {};
    for (const name of OUTPUT_NAMES) arrays[name] = out[name].data as Float32Array;
    return decode(arrays, padWidth, padHeight);
  }

  /** Dual-scale detection, merge, ordering and square crops of backend face_detection.py. */
  async detect(image: Raster): Promise<Detection> {
    const started = now();
    const { width, height } = image;
    const boxes: number[][] = [];
    const scores: number[] = [];
    const marks: number[][] = [];
    for (const edge of DETECTION_EDGES) {
      const factor = Math.min(1, edge / Math.max(width, height));
      const tw = Math.max(32, roundHalfEven(width * factor));
      const th = Math.max(32, roundHalfEven(height * factor));
      for (const face of await this.detectOnce(resizeLanczos(image, tw, th))) {
        const [x, y, w, h] = face.box;
        const box = [(x * width) / tw, (y * height) / th, (w * width) / tw, (h * height) / th];
        if (box.every(Number.isFinite) && Math.min(box[2], box[3]) > 0 && Number.isFinite(face.score)) {
          boxes.push(box);
          scores.push(face.score);
          marks.push(face.landmarks.map((v, i) => (i % 2 === 0 ? (v * width) / tw : (v * height) / th)));
        }
      }
    }
    const kept = boxes.length ? nmsBoxes(boxes, scores, SCORE_THRESHOLD, NMS_THRESHOLD) : [];
    if (kept.length > MAX_FACES) return { faces: [], tooMany: true, detectMs: now() - started };
    kept.sort((a, b) => boxes[a][0] - boxes[b][0] || boxes[a][1] - boxes[b][1]);
    const faces: Face[] = [];
    for (const i of kept) {
      const [x, y, w, h] = boxes[i];
      if (x >= width || y >= height || x + w <= 0 || y + h <= 0) continue;
      const crop = squareCrop(boxes[i], width, height);
      if (!crop) continue; // the backend rejected the whole photo here; we skip the one face
      faces.push({
        id: faces.length + 1,
        box: [x, y, w, h],
        landmarks: marks[i],
        score: scores[i],
        crop,
        input: faceInput(image, crop),
      });
    }
    return { faces, tooMany: false, detectMs: now() - started };
  }

  /** Ensemble probabilities for 48x48 grayscale inputs (pixels / 255). */
  async classify(inputs: Raster[]): Promise<number[][]> {
    if (!inputs.length) return [];
    const size = 48 * 48;
    const data = new Float32Array(inputs.length * size);
    inputs.forEach((input, n) => {
      if (input.channels !== 1 || input.width !== 48 || input.height !== 48) throw new Error('expected 48x48 L');
      for (let i = 0; i < size; i++) data[n * size + i] = input.data[i] / 255;
    });
    const tensor = new this.ort.Tensor('float32', data, [inputs.length, 1, 48, 48]);
    const out = await this.classifier.run({ [this.classifier.inputNames[0]]: tensor });
    const probs = out[this.classifier.outputNames[0]].data as Float32Array;
    return inputs.map((_, n) => Array.from(probs.subarray(n * 7, n * 7 + 7)));
  }

  async analyzePhoto(image: Raster): Promise<PhotoResult> {
    const detection = await this.detect(image);
    const started = now();
    const probabilities = await this.classify(detection.faces.map((f) => f.input));
    return { ...detection, width: image.width, height: image.height, probabilities, classifyMs: now() - started };
  }

  /** LIVE frame: detect, keep following one target, gate on quality, classify it. */
  async analyzeFrame(image: Raster, previous: number[] | null, point: [number, number] | null): Promise<FrameResult> {
    const detection = await this.detect(image);
    const faces = detection.faces.map((f) => ({
      id: f.id,
      normalized: normalizedBox(f.box, image.width, image.height),
      score: f.score,
      area: f.box[2] * f.box[3],
    }));
    const result: FrameResult = {
      status: detection.tooMany ? 'too_many' : faces.length ? 'target_lost' : 'no_face',
      width: image.width,
      height: image.height,
      faces: faces.map(({ id, normalized, score }) => ({ id, normalized, score })),
      selectedId: null,
      selectedBox: null,
      input: null,
      quality: null,
      probabilities: null,
      detectMs: detection.detectMs,
      classifyMs: 0,
    };
    const selected = selectFace(faces, previous, point);
    if (!selected) return result;
    const face = detection.faces.find((f) => f.id === selected.id)!;
    result.selectedId = selected.id;
    result.selectedBox = selected.normalized;
    result.input = face.input;
    result.quality = quality(face.input);
    if (result.quality.sharpness < MIN_SHARPNESS || result.quality.contrast < MIN_CONTRAST) {
      result.status = 'low_quality';
      return result;
    }
    const started = now();
    [result.probabilities] = await this.classify([face.input]);
    result.classifyMs = now() - started;
    result.status = 'ok';
    return result;
  }
}
