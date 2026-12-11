import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import './SyncGrid.css';

type Col = { key: string; label: string; sub?: string; ours?: boolean };
type Opt = { key: string; label: string; note?: string };
type Props = {
  id: string;
  cols: Col[];
  clips: Opt[];
  options?: Opt[];        // an extra selector (e.g. kick strength or baseline method); {opt} in pattern/col key
  optionLabel?: string;
  pattern: string;        // e.g. "media/compare/c{clip}_{col}.mp4"
  cols4?: boolean;        // lay the columns out as a 2-row grid on wide screens
  ratio?: string;         // css aspect-ratio of one tile
};

const fill = (p: string, clip: string, col: string, opt: string) =>
  p.replace('{clip}', clip).replace('{col}', col === '{opt}' ? opt : col).replace('{opt}', opt);

export default function SyncGrid({ id, cols, clips, options, optionLabel, pattern, ratio = '16 / 9' }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const vids = useRef<(HTMLVideoElement | null)[]>([]);
  const barRef = useRef<HTMLElement>(null);
  const sliderRef = useRef<HTMLDivElement>(null);
  const visibleRef = useRef(false);
  const [clip, setClip] = useState(clips[0].key);
  const [opt, setOpt] = useState(options ? options[0].key : '');
  const [on, setOn] = useState(false);
  const [playing, setPlaying] = useState(true);

  // load when near viewport; pause when offscreen
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => {
      visibleRef.current = e.isIntersecting;
      if (e.isIntersecting) setOn(true);
      vids.current.forEach(v => {
        if (!v) return;
        if (e.isIntersecting && playing) {
          if (v.readyState >= 3) v.play().catch(() => {});
        } else {
          v.pause();
        }
      });
    }, { rootMargin: '240px 0px', threshold: 0.05 });
    if (box.current) io.observe(box.current);
    return () => io.disconnect();
  }, [playing]);

  // coordinated start + gentle playbackRate sync (avoids decoder-flushing hard seeks)
  useEffect(() => {
    if (!on) return;
    const list = vids.current.slice(0, cols.length).filter((v): v is HTMLVideoElement => v !== null);
    const lead = list[0];
    if (!lead) return;

    let started = false;
    const startAll = () => {
      if (started || !playing || !visibleRef.current) return;
      started = true;
      list.forEach(v => { v.playbackRate = 1.0; v.play().catch(() => {}); });
    };
    const checkReady = () => {
      if (list.every(v => v.readyState >= 3)) startAll();
    };

    list.forEach(v => {
      v.playbackRate = 1.0;
      v.addEventListener('canplay', checkReady);
    });
    checkReady();
    // fallback so a slow stream never blocks forever
    const fallbackTimer = window.setTimeout(startAll, 1200);

    const sync = () => {
      const pct = lead.duration ? Math.min(100, Math.max(0, (lead.currentTime / lead.duration) * 100)) : 0;
      if (barRef.current) barRef.current.style.width = `${pct}%`;
      if (sliderRef.current) sliderRef.current.setAttribute('aria-valuenow', String(Math.round(pct)));
      const t0 = lead.currentTime;
      for (let i = 1; i < list.length; i++) {
        const v = list[i];
        if (v.readyState < 2 || v.seeking) continue;
        const drift = t0 - v.currentTime;
        if (Math.abs(drift) > 0.75) {
          v.playbackRate = 1.0;
          v.currentTime = t0;
        } else if (drift > 0.08) {
          v.playbackRate = 1.08;
        } else if (drift < -0.08) {
          v.playbackRate = 0.92;
        } else if (v.playbackRate !== 1.0) {
          v.playbackRate = 1.0;
        }
      }
    };

    const restart = () => {
      list.forEach(v => {
        v.playbackRate = 1.0;
        v.currentTime = 0;
        if (playing && visibleRef.current) v.play().catch(() => {});
      });
    };

    lead.addEventListener('timeupdate', sync);
    lead.addEventListener('ended', restart);
    return () => {
      window.clearTimeout(fallbackTimer);
      list.forEach(v => v.removeEventListener('canplay', checkReady));
      lead.removeEventListener('timeupdate', sync);
      lead.removeEventListener('ended', restart);
    };
  }, [clip, opt, on, playing, cols.length]);

  const toggle = () => {
    const next = !playing;
    setPlaying(next);
    vids.current.forEach(v => {
      if (!v) return;
      v.playbackRate = 1.0;
      if (next) v.play().catch(() => {});
      else v.pause();
    });
  };
  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    if (barRef.current) barRef.current.style.width = `${f * 100}%`;
    vids.current.forEach(v => {
      if (v && v.duration) {
        v.playbackRate = 1.0;
        v.currentTime = f * v.duration;
      }
    });
  };

  const activeClip = clips.find(c => c.key === clip);
  const activeOpt = options?.find(o => o.key === opt);

  return <div className={`sg${cols.length === 1 ? ' sg-single' : ''}`} ref={box} id={id}>
    <div className="sg-bar">
      <div className="sg-chips" role="tablist" aria-label="Clip">
        {clips.map(c => <button key={c.key} type="button" role="tab" aria-selected={c.key === clip} className={c.key === clip ? 'on' : ''} onClick={() => setClip(c.key)}>{c.label}</button>)}
      </div>
      {options && <div className="sg-chips sg-opts" role="tablist" aria-label={optionLabel}>
        {optionLabel && <span>{optionLabel}</span>}
        {options.map(o => <button key={o.key} type="button" role="tab" aria-selected={o.key === opt} className={o.key === opt ? 'on' : ''} onClick={() => setOpt(o.key)}>{o.label}</button>)}
      </div>}
    </div>
    {activeClip?.note && <p className="sg-note">{activeClip.note}</p>}
    <div className={`sg-grid sg-n${cols.length}`}>
      {cols.map((c, i) => {
        const src = fill(pattern, clip, c.key, opt);
        const lbl = c.key === '{opt}' && activeOpt ? activeOpt.label : c.label;
        return <figure key={c.key} className={c.ours ? 'ours' : ''}>
          <div className="sg-frame" style={{ aspectRatio: ratio }}>
            <video ref={el => { vids.current[i] = el; }} key={src} src={on ? media(src) : undefined} poster={media(src.replace(/\.mp4$/, '.webp'))}
              muted playsInline preload={on ? 'auto' : 'none'} />
          </div>
          <figcaption><b>{lbl}</b>{c.sub && <small>{c.sub}</small>}</figcaption>
        </figure>;
      })}
    </div>
    <div className="sg-ctrl">
      <button type="button" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
        {playing ? <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4h3v12H6zm5 0h3v12h-3z" /></svg> : <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m7 4 9 6-9 6z" /></svg>}
      </button>
      <div ref={sliderRef} className="sg-seek" onClick={seek} role="slider" aria-label="Time" aria-valuemin={0} aria-valuemax={100} aria-valuenow={0} tabIndex={0}><i ref={barRef} style={{ width: '0%' }} /></div>
    </div>
  </div>;
}
