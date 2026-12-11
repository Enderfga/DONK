import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import './AnimFigure.css';

type Badge = { src: string; bbox: number[] };
type Slot = { key: string; video: string; poster: string; box: number[]; badges: Badge[] };
type Step = { title: string; text: string; rects: number[][] };
type Layout = { width: number; height: number; radius: number; slots: Slot[]; tokens: number[][]; steps: Step[];
  track: { y: number; x0: number; xm: number; x1: number } };
type Props = { layout: Layout; dir: string; label: string };

const pct = (b: number[]) => ({ left: `${b[0]}%`, top: `${b[1]}%`, width: `${b[2]}%`, height: `${b[3]}%` });
const STEP_MS = 4800;
const OVERVIEW_MS = 4200;

export default function AnimMethod({ layout, dir, label }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const vids = useRef<(HTMLVideoElement | null)[]>([]);
  const [on, setOn] = useState(false);
  const [visible, setVisible] = useState(false);
  const [step, setStep] = useState(-1);
  const [auto, setAuto] = useState(true);
  const [full, setFull] = useState(false);
  const [still, setStill] = useState(false);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { setStill(true); setFull(true); setAuto(false); }
    const io = new IntersectionObserver(([e]) => {
      setVisible(e.isIntersecting);
      if (e.isIntersecting) setOn(true);
      vids.current.forEach(v => { if (!v) return; if (e.isIntersecting) v.play().catch(() => {}); else v.pause(); });
    }, { rootMargin: '100px 0px', threshold: 0.15 });
    if (box.current) io.observe(box.current);
    return () => io.disconnect();
  }, []);

  // advance the walkthrough only while the figure is on screen; start with full overview (-1)
  useEffect(() => {
    if (!auto || !visible || full) return;
    const ms = step < 0 ? OVERVIEW_MS : STEP_MS;
    const t = setTimeout(() => setStep(s => (s + 1 >= layout.steps.length ? -1 : s + 1)), ms);
    return () => clearTimeout(t);
  }, [auto, visible, full, step, layout.steps.length]);

  const showFull = full || step < 0;
  const cur = layout.steps[step >= 0 ? step : 0];
  const holes = [cur.rects[0], cur.rects[1] ?? cur.rects[0]];
  const r = `${(layout.radius / layout.width) * 100}cqw`;
  const { track } = layout;
  return <div className="amethod">
    <div className={`afig${showFull ? ' afig-full' : ''}`} ref={box} style={{ aspectRatio: `${layout.width} / ${layout.height}` }} role="img" aria-label={label}>
      <img className="afig-base" src={media(`${dir}/base.webp`)} alt="" />
      {layout.slots.map((s, i) => <video key={s.key} className="afig-v" ref={el => { vids.current[i] = el; }}
        style={{ ...pct(s.box), borderRadius: r }} src={on && !still ? media(`${dir}/${s.video}`) : undefined}
        poster={media(`${dir}/${s.poster}`)} muted loop playsInline autoPlay preload="none" />)}
      {layout.slots.flatMap(s => s.badges.map((b, j) => <img key={`${s.key}-${j}`} className="afig-badge" style={pct(b.bbox)} src={media(`${dir}/${b.src}`)} alt="" />))}
      {/* step 1: every token starts as noise and settles, all at the same noise level */}
      <div className={`afig-noise${step === 0 && !showFull ? ' run' : ''}`} aria-hidden="true">
        {layout.tokens.map((t, i) => <i key={i} style={{ ...pct(t), animationDelay: `${(i % 7) * 0.05}s` }} />)}
      </div>
      {/* step 5: one jump from noise to clean equals two half jumps */}
      <div className={`afig-track${step === 4 && !showFull ? ' run' : ''}`} aria-hidden="true" style={{ top: `${track.y}%` }}>
        <i className="one" style={{ ['--x0' as string]: `${track.x0}%`, ['--x1' as string]: `${track.x1}%` }} />
        <i className="half" style={{ ['--x0' as string]: `${track.x0}%`, ['--xm' as string]: `${track.xm}%`, ['--x1' as string]: `${track.x1}%` }} />
      </div>
      {/* spotlight: the panels of the current step stay bright, the rest fades */}
      <svg className="afig-spot" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <defs><mask id="afig-mask">
          <rect x="0" y="0" width="100" height="100" fill="#fff" />
          {holes.map((h, i) => <rect key={i} className="hole" x={h[0]} y={h[1]} width={h[2]} height={h[3]} rx="0.8" ry="1.6" fill="#000" />)}
        </mask></defs>
        <rect x="0" y="0" width="100" height="100" fill="rgba(248,250,252,.78)" mask="url(#afig-mask)" />
        {holes.map((h, i) => <rect key={i} className="ring" x={h[0]} y={h[1]} width={h[2]} height={h[3]} rx="0.8" ry="1.6" />)}
      </svg>
    </div>
    <div className="amethod-steps">
      <ol>
        {layout.steps.map((s, i) => <li key={i} className={i === step && !showFull ? 'on' : ''}>
          <button type="button" onClick={() => { setStep(i); setFull(false); setAuto(false); }}>
            <b>{i + 1}</b><span><strong>{s.title}</strong><small>{s.text}</small></span>
            {i === step && !showFull && auto && <em key={step} style={{ animationDuration: `${STEP_MS}ms` }} />}
          </button>
        </li>)}
      </ol>
      <div className="amethod-ctrl">
        <button type="button" onClick={() => { setFull(false); setAuto(a => !a); }}>{auto && !full ? 'Pause' : 'Play'}</button>
        <button type="button" className={showFull ? 'on' : ''} onClick={() => { setFull(f => !f); setStep(-1); setAuto(false); }}>Full figure</button>
      </div>
    </div>
  </div>;
}
