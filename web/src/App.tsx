import { useEffect, useState } from 'react';
import { getEngine } from './engine.ts';
import type { EngineState } from './engine.ts';
import { initialLang, STRINGS } from './i18n.ts';
import type { Lang } from './i18n.ts';
import { LivePanel } from './components/LivePanel.tsx';
import { PhotoPanel } from './components/PhotoPanel.tsx';
import { ModelCard } from './components/ModelCard.tsx';

type Mode = 'photo' | 'live';

export function App() {
  const engine = getEngine();
  const [engineState, setEngineState] = useState<EngineState>(engine.state);
  const [lang, setLang] = useState<Lang>(initialLang);
  const [mode, setMode] = useState<Mode>('photo');
  const t = STRINGS[lang];
  const ready = engineState.status === 'ready';

  useEffect(() => engine.subscribe(setEngineState), [engine]);
  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    localStorage.setItem('emotionlab-lang', lang);
  }, [lang]);

  return (
    <div className="page">
      <header className="masthead">
        <div className="brand">
          <span className="mark" aria-hidden="true" />
          <span className="wordmark">{t.title}</span>
          <span className="subbrand mono">HUMAN SIGNAL · WEB</span>
        </div>
        <button type="button" className="lang" onClick={() => setLang(lang === 'zh' ? 'en' : 'zh')}>
          {lang === 'zh' ? 'English' : '中文'}
        </button>
      </header>

      <section className="hero">
        <h1>{t.tagline}</h1>
        <p className="intro">{t.intro}</p>
        <ul className="badges">
          {t.badges.map((b) => (
            <li key={b}>{b}</li>
          ))}
        </ul>
      </section>

      <div className="toolbar">
        <div className="tabs" role="tablist">
          {(['photo', 'live'] as const).map((m) => (
            <button key={m} type="button" role="tab" aria-selected={mode === m} className={mode === m ? 'tab active' : 'tab'} onClick={() => setMode(m)}>
              {t.tabs[m]}
            </button>
          ))}
        </div>
        <EngineStatus state={engineState} t={t} />
      </div>

      {/* The photo panel stays mounted so its result survives a visit to LIVE;
          the live panel unmounts, which releases the camera. */}
      <div hidden={mode !== 'photo'}>
        <PhotoPanel engine={engine} ready={ready} lang={lang} t={t} />
      </div>
      {mode === 'live' && <LivePanel engine={engine} ready={ready} lang={lang} t={t} />}

      <ModelCard lang={lang} t={t} />

      <section className="how">
        <h2>{t.how.title}</h2>
        <ol>
          {t.how.steps.map(([title, body], i) => (
            <li key={title}>
              <span className="step mono">{String(i + 1).padStart(2, '0')}</span>
              <strong>{title}</strong>
              <p>{body}</p>
            </li>
          ))}
        </ol>
      </section>

      <footer className="footer">
        <p className="disclaimer">{t.disclaimer}</p>
        <p className="muted small">{t.credits}</p>
      </footer>
    </div>
  );
}

function EngineStatus({ state, t }: { state: EngineState; t: (typeof STRINGS)['zh'] }) {
  if (state.status === 'ready') return <span className="engine ready mono">{t.engine.ready(state.loadMs)}</span>;
  if (state.status === 'failed') return <span className="engine failed">{`${t.engine.failed}: ${state.message}`}</span>;
  const pct = state.total ? Math.min(100, (state.loaded / state.total) * 100) : 0;
  const mb = (bytes: number) => (bytes / 1e6).toFixed(1);
  return (
    <span className="engine loading mono">
      {pct >= 100
        ? t.engine.starting
        : `${t.engine.loading} ${pct.toFixed(0)}% · ${mb(state.loaded)} / ${mb(state.total)} MB`}
      <span className="progress" style={{ width: `${pct}%` }} />
    </span>
  );
}
