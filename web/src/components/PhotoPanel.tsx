import { useEffect, useRef, useState } from 'react';
import type { Engine } from '../engine.ts';
import type { PhotoResult } from '../lib/pipeline.ts';
import { argmax } from '../lib/live.ts';
import { EMOTIONS } from '../i18n.ts';
import type { Lang, Strings } from '../i18n.ts';
import { InputPreview } from './InputPreview.tsx';
import { ProbabilityBars, TopLabel } from './ProbabilityBars.tsx';

const MAX_PIXELS = 25_000_000;
const SAMPLE = 'samples/sts-135-crew.jpg';
/** Phones and tablets cannot drag files in, so the drop zone just asks for a tap. */
const TOUCH = typeof matchMedia === 'function' && matchMedia('(hover: none) and (pointer: coarse)').matches;

type State =
  | { kind: 'idle' }
  | { kind: 'busy'; url: string }
  | { kind: 'done'; url: string; result: PhotoResult; decodeMs: number }
  | { kind: 'error'; url: string | null; message: string };

interface Props {
  engine: Engine;
  ready: boolean;
  lang: Lang;
  t: Strings;
}

export function PhotoPanel({ engine, ready, lang, t }: Props) {
  const [state, setState] = useState<State>({ kind: 'idle' });
  const [selected, setSelected] = useState(1);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const urlRef = useRef<string | null>(null);

  useEffect(() => () => void (urlRef.current && URL.revokeObjectURL(urlRef.current)), []);

  async function analyze(blob: Blob) {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const url = URL.createObjectURL(blob);
    urlRef.current = url;
    setState({ kind: 'busy', url });
    let bitmap: ImageBitmap;
    try {
      bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    } catch {
      setState({ kind: 'error', url: null, message: t.photo.decodeFailed });
      return;
    }
    if (bitmap.width * bitmap.height > MAX_PIXELS) {
      bitmap.close();
      setState({ kind: 'error', url: null, message: t.photo.tooLarge });
      return;
    }
    try {
      const { result, decodeMs } = await engine.analyzePhoto(bitmap);
      if (urlRef.current !== url) return;
      const largest = result.faces.reduce((a, f) => (f.box[2] * f.box[3] > a.box[2] * a.box[3] ? f : a), result.faces[0]);
      setSelected(largest?.id ?? 1);
      if (result.tooMany) setState({ kind: 'error', url, message: t.photo.tooMany });
      else setState({ kind: 'done', url, result, decodeMs });
    } catch (error) {
      setState({ kind: 'error', url, message: error instanceof Error ? error.message : String(error) });
    }
  }

  async function loadSample() {
    const response = await fetch(new URL(SAMPLE, document.baseURI));
    await analyze(await response.blob());
  }

  function onFiles(files: FileList | null) {
    const file = files?.[0];
    if (file) void analyze(file);
  }

  const picker = (
    <input ref={input} type="file" accept="image/*" hidden onChange={(e) => onFiles(e.currentTarget.files)} />
  );

  if (state.kind === 'idle' || (state.kind === 'error' && !state.url)) {
    return (
      <section className="panel photo-empty">
        {picker}
        <button
          type="button"
          className={dragging ? 'dropzone dragging' : 'dropzone'}
          disabled={!ready}
          onClick={() => input.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            onFiles(e.dataTransfer.files);
          }}
        >
          <span className="dropzone-title">{TOUCH ? t.photo.dropTitleTouch : t.photo.dropTitle}</span>
          <span className="dropzone-hint">{t.photo.dropHint}</span>
        </button>
        <div className="sample-row">
          <button type="button" className="ghost" disabled={!ready} onClick={() => void loadSample()}>
            {t.photo.sample}
          </button>
          <span className="muted">{t.photo.sampleCredit}</span>
        </div>
        {state.kind === 'error' && <p className="notice error">{state.message}</p>}
      </section>
    );
  }

  const result = state.kind === 'done' ? state.result : null;
  const face = result?.faces.find((f) => f.id === selected) ?? result?.faces[0];
  const probabilities = face && result ? result.probabilities[result.faces.indexOf(face)] : null;

  return (
    <section className="panel photo-result">
      {picker}
      <div className="stage">
        <div className="photo-frame">
          <img src={state.url ?? undefined} alt="" />
          {result && (
            <svg viewBox={`0 0 ${result.width} ${result.height}`} preserveAspectRatio="none" className="overlay">
              {result.faces.map((f) => (
                <g key={f.id} className={f.id === face?.id ? 'box selected' : 'box'} onClick={() => setSelected(f.id)}>
                  <rect x={f.box[0]} y={f.box[1]} width={f.box[2]} height={f.box[3]} vectorEffect="non-scaling-stroke" />
                </g>
              ))}
            </svg>
          )}
          {result &&
            result.faces.map((f) => (
              <button
                key={f.id}
                type="button"
                className={f.id === face?.id ? 'box-tag selected' : 'box-tag'}
                style={{ left: `${(f.box[0] / result.width) * 100}%`, top: `${(f.box[1] / result.height) * 100}%` }}
                onClick={() => setSelected(f.id)}
              >
                {f.id}
              </button>
            ))}
          {state.kind === 'busy' && <div className="busy">{t.photo.analyzing}</div>}
        </div>
        <div className="stage-footer">
          <button type="button" className="ghost" onClick={() => input.current?.click()}>
            {t.photo.another}
          </button>
          {state.kind === 'done' && (
            <span className="muted mono">
              {t.photo.timing(state.decodeMs, state.result.detectMs, state.result.classifyMs)}
            </span>
          )}
        </div>
      </div>

      <aside className="readout">
        {state.kind === 'error' && <p className="notice error">{state.message}</p>}
        {result && !result.faces.length && <p className="notice">{t.photo.noFace}</p>}
        {result && result.faces.length > 0 && face && probabilities && (
          <>
            <p className="muted">{t.photo.faces(result.faces.length)}</p>
            {result.faces.length > 1 && (
              <div className="face-chips" role="tablist">
                {result.faces.map((f, i) => (
                  <button
                    key={f.id}
                    type="button"
                    role="tab"
                    aria-selected={f.id === face.id}
                    className={f.id === face.id ? 'chip selected' : 'chip'}
                    onClick={() => setSelected(f.id)}
                  >
                    <span className="mono">{f.id}</span> {EMOTIONS[lang][argmax(result.probabilities[i])]}
                  </button>
                ))}
              </div>
            )}
            <div className="readout-head">
              <InputPreview input={face.input} label={t.result.input} />
              <div>
                <TopLabel probabilities={probabilities} lang={lang} caption={`${t.photo.face(face.id)} · ${t.result.top}`} />
                <p className="muted mono small">
                  {t.result.detection} {face.score.toFixed(3)}
                </p>
              </div>
            </div>
            <ProbabilityBars probabilities={probabilities} lang={lang} />
          </>
        )}
      </aside>
    </section>
  );
}
