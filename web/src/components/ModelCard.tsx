import type { CSSProperties, ReactNode } from 'react';
import { EMOTIONS } from '../i18n.ts';
import type { Lang, Strings } from '../i18n.ts';
import { PRIVATE_TEST, PUBLIC_LADDER, TEST_SAMPLES } from '../lib/evaluation.ts';

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

function Bar({ label, value, text, top = false }: { label: ReactNode; value: number; text: string; top?: boolean }) {
  return (
    <li className={top ? 'bar top' : 'bar'}>
      <span className="bar-label">{label}</span>
      <span className="bar-track">
        <span className="bar-fill" style={{ width: `${value * 100}%` }} />
      </span>
      <span className="bar-value">{text}</span>
    </li>
  );
}

function ConfusionMatrix({ lang, t }: { lang: Lang; t: Strings }) {
  const m = t.modelCard;
  const names = EMOTIONS[lang];
  return (
    <div className="confusion-wrap">
      <table className="confusion">
        <thead>
          <tr>
            <th className="corner" scope="col">
              <span>{m.matrixTrue} ↓</span>
              <span>{m.matrixPredicted} →</span>
            </th>
            {names.map((name, j) => (
              <th key={name} scope="col">
                <span className="full">{name}</span>
                <span className="short">{m.short[j]}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {PRIVATE_TEST.confusion.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0);
            return (
              <tr key={names[i]}>
                <th scope="row">
                  {names[i]}
                  <small>{m.support(total)}</small>
                </th>
                {row.map((count, j) => {
                  const share = count / total;
                  return (
                    <td
                      key={j}
                      className={i === j ? 'hit' : undefined}
                      style={{ '--share': share.toFixed(3) } as CSSProperties}
                      title={m.cell(names[i], names[j], count, share)}
                    >
                      <span className={share > 0.45 ? 'cell dark' : 'cell'}>
                        {(share * 100).toFixed(0)}%<small>{count}</small>
                      </span>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function ModelCard({ lang, t }: { lang: Lang; t: Strings }) {
  const m = t.modelCard;
  return (
    <section className="model-card">
      <h2>{m.title}</h2>
      <div className="card-grid">
        <div>
          <h3>{m.heldOutTitle}</h3>
          <ol className="bars metric">
            <Bar
              top
              label={m.models.ensemble}
              value={PRIVATE_TEST.correct / TEST_SAMPLES}
              text={percent(PRIVATE_TEST.correct / TEST_SAMPLES)}
            />
          </ol>
          <p className="muted small">{m.heldOutNote(PRIVATE_TEST.correct, TEST_SAMPLES, PRIVATE_TEST.macroF1)}</p>
          <h3 className="spaced">{m.ladderTitle}</h3>
          <ol className="bars metric">
            {PUBLIC_LADDER.map(({ key, correct }) => (
              <Bar key={key} label={m.models[key]} value={correct / TEST_SAMPLES} text={percent(correct / TEST_SAMPLES)} />
            ))}
          </ol>
          <p className="muted small">{m.ladderNote}</p>
        </div>
        <div>
          <h3>{m.classTitle}</h3>
          <ol className="bars metric">
            {PRIVATE_TEST.perClass.map(({ f1, support }, i) => (
              <Bar
                key={i}
                label={
                  <>
                    {EMOTIONS[lang][i]}
                    <small>{m.support(support)}</small>
                  </>
                }
                value={f1}
                text={f1.toFixed(2)}
              />
            ))}
          </ol>
          <p className="muted small">{m.classNote}</p>
        </div>
      </div>
      <div className="confusion-block">
        <h3>{m.matrixTitle}</h3>
        <ConfusionMatrix lang={lang} t={t} />
        <p className="muted small">{m.matrixNote}</p>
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
