import { argmax } from '../lib/live.ts';
import { EMOTIONS } from '../i18n.ts';
import type { Lang } from '../i18n.ts';

interface Props {
  probabilities: readonly number[];
  /** Optional second distribution drawn as a thin marker (LIVE: the raw frame). */
  marker?: readonly number[] | null;
  lang: Lang;
}

export function ProbabilityBars({ probabilities, marker, lang }: Props) {
  const top = argmax(probabilities);
  const other: Lang = lang === 'zh' ? 'en' : 'zh';
  return (
    <ol className="bars">
      {probabilities.map((p, i) => (
        <li key={i} className={i === top ? 'bar top' : 'bar'}>
          <span className="bar-label">
            {EMOTIONS[lang][i]}
            <small>{EMOTIONS[other][i]}</small>
          </span>
          <span className="bar-track" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={p}>
            <span className="bar-fill" style={{ width: `${(p * 100).toFixed(2)}%` }} />
            {marker && <span className="bar-marker" style={{ left: `${(marker[i] * 100).toFixed(2)}%` }} />}
          </span>
          <span className="bar-value">{(p * 100).toFixed(1)}%</span>
        </li>
      ))}
    </ol>
  );
}

export function TopLabel({ probabilities, lang, caption }: { probabilities: readonly number[]; lang: Lang; caption: string }) {
  const top = argmax(probabilities);
  const other: Lang = lang === 'zh' ? 'en' : 'zh';
  return (
    <div className="top-label">
      <span className="caption">{caption}</span>
      <strong>{EMOTIONS[lang][top]}</strong>
      <span className="secondary">
        {EMOTIONS[other][top]} · {(probabilities[top] * 100).toFixed(1)}%
      </span>
    </div>
  );
}
