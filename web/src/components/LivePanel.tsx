import { useEffect, useRef, useState } from 'react';
import type { CSSProperties, MouseEvent } from 'react';
import type { Engine } from '../engine.ts';
import type { FrameResult } from '../lib/pipeline.ts';
import { argmax, percentile, shouldTrack, smooth, withTrackedTarget } from '../lib/live.ts';
import type { Scene } from '../lib/live.ts';
import { EMOTIONS } from '../i18n.ts';
import type { Lang, Strings } from '../i18n.ts';
import { InputPreview } from './InputPreview.tsx';
import { ProbabilityBars, TopLabel } from './ProbabilityBars.tsx';

/** Frames are sampled at <= 960 px long edge, like the original LIVE client. */
const MAX_EDGE = 960;
/** Frame floor while a face is followed: about one frame of a 30 fps camera. */
const MIN_INTERVAL_MS = 33;
/** Frame floor while nobody is followed (full scans only), to spare the battery. */
const IDLE_INTERVAL_MS = 80;
/** Forget the smoothed reading and the tracked target after this long without them. */
const STALE_MS = 1800;
/** `?debug=1` shows a timing panel on the video, for measuring real devices. */
const DEBUG = new URLSearchParams(location.search).has('debug');
const DEBUG_WINDOW = 120;

interface Sample {
  at: number;
  total: number;
  detect: number;
  classify: number;
  tracked: boolean;
}

interface DebugStats {
  frames: number;
  fps: number;
  p50: number;
  p95: number;
  detect: number;
  classify: number;
  other: number;
  tracked: number;
  source: string;
}

function debugStats(samples: Sample[], frames: number, source: string): DebugStats {
  const span = samples.length > 1 ? samples[samples.length - 1].at - samples[0].at : 0;
  const median = (pick: (s: Sample) => number) => percentile(samples.map(pick), 0.5);
  return {
    frames,
    fps: span > 0 ? ((samples.length - 1) * 1000) / span : 0,
    p50: median((s) => s.total),
    p95: percentile(samples.map((s) => s.total), 0.95),
    detect: median((s) => s.detect),
    classify: median((s) => s.classify),
    other: median((s) => s.total - s.detect - s.classify),
    tracked: samples.length ? samples.filter((s) => s.tracked).length / samples.length : 0,
    source,
  };
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

interface Loop {
  running: boolean;
  stream: MediaStream | null;
  previous: number[] | null;
  point: [number, number] | null;
  smoothed: number[] | null;
  lastOk: number;
  lastFace: number;
  stamps: number[];
  samples: Sample[];
  frames: number;
  /** Last frame found the followed face; when the last full scan ran; whether it saw others. */
  found: boolean;
  scannedAt: number;
  crowd: boolean;
  /** Faces of the last full scan, drawn on tracking frames (which only see the target). */
  scene: Scene | null;
}

interface Props {
  engine: Engine;
  ready: boolean;
  lang: Lang;
  t: Strings;
}

export function LivePanel({ engine, ready, lang, t }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const frameBox = useRef<HTMLDivElement>(null);
  const loop = useRef<Loop>({
    running: false, stream: null, previous: null, point: null, smoothed: null, lastOk: 0, lastFace: 0, stamps: [], samples: [], frames: 0,
    found: false, scannedAt: 0, crowd: false, scene: null,
  });
  const [camera, setCamera] = useState<'off' | 'opening' | 'on'>('off');
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState<FrameResult | null>(null);
  const [smoothed, setSmoothed] = useState<number[] | null>(null);
  const [rate, setRate] = useState<{ fps: number; ms: number } | null>(null);
  const [stats, setStats] = useState<DebugStats | null>(null);

  function stop() {
    const s = loop.current;
    s.running = false;
    s.stream?.getTracks().forEach((track) => track.stop());
    Object.assign(s, {
      stream: null, previous: null, point: null, smoothed: null, stamps: [], samples: [], frames: 0,
      found: false, scannedAt: 0, crowd: false, scene: null,
    });
    if (video.current) video.current.srcObject = null;
    setCamera('off');
    setFrame(null);
    setSmoothed(null);
    setRate(null);
    setStats(null);
  }

  useEffect(() => stop, []);

  async function start() {
    setError(null);
    setCamera('opening');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
      loop.current.stream = stream;
      video.current!.srcObject = stream;
      await video.current!.play();
      setCamera('on');
      // On a phone the readout sits below the video: bring the video (and its badge) into view.
      if (matchMedia('(max-width: 860px)').matches) frameBox.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      loop.current.running = true;
      void run();
    } catch (e) {
      const name = e instanceof Error ? e.name : '';
      stop();
      setError(t.live.errors[name] ?? t.live.errors.default);
    }
  }

  async function run() {
    const s = loop.current;
    while (s.running) {
      const v = video.current;
      if (!v || v.readyState < 2 || !v.videoWidth) {
        await sleep(50);
        continue;
      }
      const scale = Math.min(1, MAX_EDGE / Math.max(v.videoWidth, v.videoHeight));
      const started = performance.now();
      let result: FrameResult;
      const point = s.point;
      s.point = null;
      const track = shouldTrack(s.previous, point, s, started);
      try {
        const bitmap = await createImageBitmap(v, {
          resizeWidth: Math.round(v.videoWidth * scale),
          resizeHeight: Math.round(v.videoHeight * scale),
          resizeQuality: 'high',
        });
        result = await engine.analyzeFrame(bitmap, s.previous, point, track);
      } catch (e) {
        if (s.running) setError(e instanceof Error ? e.message : String(e));
        stop();
        return;
      }
      if (!s.running) return;
      const time = performance.now();
      s.found = result.selectedBox !== null;
      let shown = result;
      if (result.scan === 'full') {
        s.scene = { faces: result.faces, selectedId: result.selectedId };
        s.scannedAt = time;
        s.crowd = result.faces.length > (result.selectedId === null ? 0 : 1);
      } else if (s.scene && result.faces.length) {
        s.scene = withTrackedTarget(s.scene, result.faces[0]);
        shown = { ...result, faces: s.scene.faces, selectedId: s.scene.selectedId };
      }
      if (result.selectedBox) s.previous = result.selectedBox;
      else if (point) s.previous = null; // clicked outside every face: back to automatic choice
      if (point && result.selectedId !== null) s.smoothed = null; // new target, new average
      if (result.faces.length) s.lastFace = time;
      else if (time - s.lastFace > STALE_MS) s.previous = null; // nobody in view: start fresh
      if (result.status === 'ok' && result.probabilities) {
        s.smoothed = smooth(result.probabilities, s.smoothed);
        s.lastOk = time;
      } else if (time - s.lastOk > STALE_MS) {
        s.smoothed = null;
      }
      s.stamps = [...s.stamps.slice(-9), time];
      const fps = s.stamps.length > 1 ? ((s.stamps.length - 1) * 1000) / (time - s.stamps[0]) : 0;
      setFrame(shown);
      setSmoothed(s.smoothed);
      setRate({ fps, ms: time - started });
      if (DEBUG) {
        s.frames += 1;
        s.samples = [...s.samples.slice(1 - DEBUG_WINDOW), { at: time, total: time - started, detect: result.detectMs, classify: result.classifyMs, tracked: result.scan === 'track' }];
        setStats(debugStats(s.samples, s.frames, `${v.videoWidth}×${v.videoHeight} → ${Math.round(v.videoWidth * scale)}×${Math.round(v.videoHeight * scale)}`));
      }
      await sleep(Math.max(0, (s.found ? MIN_INTERVAL_MS : IDLE_INTERVAL_MS) - (time - started)));
    }
  }

  function pick(event: MouseEvent<HTMLDivElement>) {
    if (camera !== 'on') return;
    const rect = event.currentTarget.getBoundingClientRect();
    // The preview is mirrored like a selfie camera; the model sees the unmirrored frame.
    const x = 1 - (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    loop.current.point = [x, y];
  }

  const status = frame ? t.live.status[frame.status] : camera === 'opening' ? t.live.opening : t.live.off;

  return (
    <section className="panel live">
      <div className="stage">
        <div
          ref={frameBox}
          className={camera === 'on' ? 'video-frame mirror' : 'video-frame mirror idle'}
          onClick={pick}
          // --ar lets CSS cap the height (portrait phone cameras) without distorting the overlay.
          style={{ '--ar': video.current?.videoWidth ? video.current.videoWidth / video.current.videoHeight : 4 / 3 } as CSSProperties}
        >
          <video ref={video} muted playsInline />
          {frame && (
            <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="overlay">
              {frame.faces.map((f) => (
                <rect
                  key={f.id}
                  className={f.id === frame.selectedId ? 'box selected' : 'box'}
                  x={f.normalized[0]}
                  y={f.normalized[1]}
                  width={f.normalized[2]}
                  height={f.normalized[3]}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
          )}
          {camera !== 'on' && <div className="video-placeholder">{status}</div>}
          {camera === 'on' && (
            <div className={smoothed ? 'live-badge ok' : 'live-badge'} aria-hidden="true">
              {smoothed ? `${EMOTIONS[lang][argmax(smoothed)]} ${(smoothed[argmax(smoothed)] * 100).toFixed(0)}%` : status}
            </div>
          )}
        </div>
        <div className="stage-footer">
          {camera === 'on' ? (
            <button type="button" className="ghost" onClick={stop}>
              {t.live.stop}
            </button>
          ) : (
            <button type="button" className="primary" disabled={!ready || camera === 'opening'} onClick={() => void start()}>
              {t.live.start}
            </button>
          )}
          {rate && <span className="muted mono">{t.live.rate(rate.fps, rate.ms)}</span>}
        </div>
        {DEBUG && stats && (
          <pre className="debug-panel" aria-hidden="true">
            {[
              `debug · WASM · 1 thread · ${navigator.hardwareConcurrency || '?'} cores`,
              `camera ${stats.source}`,
              `${stats.fps.toFixed(1)} fps over last ${Math.min(stats.frames, DEBUG_WINDOW)} frames`,
              `frame p50 ${stats.p50.toFixed(0)} ms · p95 ${stats.p95.toFixed(0)} ms`,
              `detect ${stats.detect.toFixed(0)} · classify ${stats.classify.toFixed(0)} · other ${stats.other.toFixed(0)} ms`,
              `tracking window ${(stats.tracked * 100).toFixed(0)}% · full scan ${(100 - stats.tracked * 100).toFixed(0)}% of frames`,
              `max ≈ ${(1000 / Math.max(stats.p50, MIN_INTERVAL_MS)).toFixed(1)} fps (${MIN_INTERVAL_MS} ms frame floor)`,
              `${stats.frames} frames`,
            ].join('\n')}
          </pre>
        )}
        <p className="muted small">{t.live.hint}</p>
      </div>

      <aside className="readout">
        {error && <p className="notice error">{error}</p>}
        <p className={frame?.status === 'ok' ? 'status ok' : 'status'}>{status}</p>
        {smoothed ? (
          <>
            <div className="readout-head">
              {frame?.input && <InputPreview input={frame.input} label={t.result.input} />}
              <TopLabel probabilities={smoothed} lang={lang} caption={t.result.top} />
            </div>
            <ProbabilityBars probabilities={smoothed} marker={frame?.probabilities} lang={lang} />
            <p className="legend muted small">
              <span className="swatch fill" /> {t.live.smoothed} <span className="swatch tick" /> {t.live.raw}
            </p>
          </>
        ) : (
          frame?.input && (
            <div className="readout-head">
              <InputPreview input={frame.input} label={t.result.input} />
            </div>
          )
        )}
      </aside>
    </section>
  );
}
