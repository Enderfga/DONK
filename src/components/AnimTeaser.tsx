import { useEffect, useRef, useState } from 'react';
import { media } from '../lib/assets';
import './AnimFigure.css';

type Slot = { key: string; video: string; poster: string; badge: string; box: number[]; bbox: number[] };
type Layout = { width: number; height: number; radius: number; slots: Slot[] };
type Props = { layout: Layout; dir: string; label: string };

// slots that show the same moment from different cameras play from one clock
const GROUPS = [['P1', 'P2', 'P3', 'P4'], ['unedited', 'edited'], ['cs2v1', 'cs2v2']];
const pct = (b: number[]) => ({ left: `${b[0]}%`, top: `${b[1]}%`, width: `${b[2]}%`, height: `${b[3]}%` });

export default function AnimTeaser({ layout, dir, label }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const vids = useRef<Record<string, HTMLVideoElement | null>>({});
  const [on, setOn] = useState(false);
  const [still, setStill] = useState(false);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { setStill(true); return; }
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) setOn(true);
      Object.values(vids.current).forEach(v => { if (!v) return; if (e.isIntersecting) v.play().catch(() => {}); else v.pause(); });
    }, { rootMargin: '150px 0px', threshold: 0.05 });
    if (box.current) io.observe(box.current);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (!on) return;
    const offs: (() => void)[] = [];
    GROUPS.forEach(([lead, ...rest]) => {
      const l = vids.current[lead];
      if (!l) return;
      const sync = () => rest.forEach(k => { const v = vids.current[k]; if (v && Math.abs(v.currentTime - l.currentTime) > 0.12) v.currentTime = l.currentTime; });
      l.addEventListener('timeupdate', sync); offs.push(() => l.removeEventListener('timeupdate', sync));
    });
    return () => offs.forEach(f => f());
  }, [on]);

  const r = `${(layout.radius / layout.width) * 100}cqw`;
  return <div className="afig" ref={box} style={{ aspectRatio: `${layout.width} / ${layout.height}` }} role="img" aria-label={label}>
    <img className="afig-base" src={media(`${dir}/base.webp`)} alt="" />
    {layout.slots.map(s => <video key={s.key} className="afig-v" ref={el => { vids.current[s.key] = el; }}
      style={{ ...pct(s.box), borderRadius: r }} src={on && !still ? media(`${dir}/${s.video}`) : undefined}
      poster={media(`${dir}/${s.poster}`)} muted loop playsInline autoPlay preload="none" />)}
    {layout.slots.map(s => <img key={`b-${s.key}`} className="afig-badge" style={pct(s.bbox)} src={media(`${dir}/${s.badge}`)} alt="" />)}
  </div>;
}
