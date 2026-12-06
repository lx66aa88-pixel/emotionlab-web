import { EMOTIONS } from '../i18n.ts';
import type { Lang, Strings } from '../i18n.ts';

/** FER2013 PublicTest (3,589 images); ONNX reproduces these counts exactly. */
const LADDER = [
  { key: 'baseline', correct: 1947 },
  { key: 't3', correct: 2453 },
  { key: 'w16', correct: 2459 },
  { key: 'w32', correct: 2511 },
  { key: 'ensemble', correct: 2606 },
] as const;
const SAMPLES = 3589;

/** Per-class F1 and test support of the shipped ensemble (frozen T3.8 record). */
const PER_CLASS = [
  { f1: 0.668, support: 467 },
  { f1: 0.771, support: 56 },
  { f1: 0.592, support: 496 },
  { f1: 0.885, support: 895 },
  { f1: 0.633, support: 653 },
  { f1: 0.851, support: 415 },
  { f1: 0.655, support: 607 },
];

export function ModelCard({ lang, t }: { lang: Lang; t: Strings }) {
  const m = t.modelCard;
  return (
    <section className="model-card">
      <h2>{m.title}</h2>
      <div className="card-grid">
        <div>
          <h3>{m.ladderTitle}</h3>
          <ol className="bars metric">
            {LADDER.map(({ key, correct }) => {
              const acc = correct / SAMPLES;
              return (
                <li key={key} className={key === 'ensemble' ? 'bar top' : 'bar'}>
                  <span className="bar-label">{m.models[key]}</span>
                  <span className="bar-track">
                    <span className="bar-fill" style={{ width: `${acc * 100}%` }} />
                  </span>
                  <span className="bar-value">{(acc * 100).toFixed(1)}%</span>
                </li>
              );
            })}
          </ol>
          <p className="muted small">{m.ladderNote}</p>
        </div>
        <div>
          <h3>{m.classTitle}</h3>
          <ol className="bars metric">
            {PER_CLASS.map(({ f1, support }, i) => (
              <li key={i} className="bar">
                <span className="bar-label">
                  {EMOTIONS[lang][i]}
                  <small>{m.support(support)}</small>
                </span>
                <span className="bar-track">
                  <span className="bar-fill" style={{ width: `${f1 * 100}%` }} />
                </span>
                <span className="bar-value">{f1.toFixed(2)}</span>
              </li>
            ))}
          </ol>
          <p className="muted small">{m.classNote}</p>
        </div>
      </div>
      <h3>{m.limitsTitle}</h3>
      <ul className="limits">
        {m.limits.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </section>
  );
}
