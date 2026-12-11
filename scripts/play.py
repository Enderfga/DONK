"""Play the multiplayer world model in a browser: up to four people each drive one player, the model renders all four views."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>DONK play</title>
<style>body{background:#111;color:#ddd;font:14px system-ui;margin:0;display:flex;flex-direction:column;align-items:center}
#bar{padding:8px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}#main{max-width:98vw;max-height:72vh;display:block;cursor:pointer}
#grid{width:360px;margin-top:6px;opacity:.9}.k{display:inline-block;min-width:26px;padding:1px 4px;margin:1px;border:1px solid #555;border-radius:4px;text-align:center;font-size:12px}
.on{background:#e8a33a;color:#000;border-color:#e8a33a}button{background:#333;color:#ddd;border:1px solid #666;padding:4px 10px;border-radius:4px}
a{color:#8cf}#help{padding:6px;color:#999;max-width:1100px;text-align:center}</style></head><body>
<div id="bar"><b>DONK</b><span id="model"></span><span id="ctl" style="color:#999"></span><span id="fps" style="min-width:90px">connecting…</span>
<span id="stat" style="color:#999"></span><button id="reset">new match</button>
<span>pages: <a href="/1">1</a> <a href="/2">2</a> <a href="/3">3</a> <a href="/4">4</a></span></div>
<div id="keys"></div>
<div id="wrap" style="position:relative;display:inline-block"><canvas id="main"></canvas>
<div id="ov" style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.55);
font-size:22px;color:#fff;cursor:pointer;text-align:center"></div>
<div id="toast" style="position:absolute;left:50%;top:12px;transform:translateX(-50%);background:rgba(232,163,58,.95);color:#000;
padding:4px 12px;border-radius:4px;display:none"></div></div><canvas id="grid"></canvas><div id="help"></div>
<script>
// Seats this page drives, from the URL: /1, /2, /12 (both on one keyboard), /3, /4.
const seats=[...new Set((location.pathname.split('/')[1]||'1').split('').map(c=>parseInt(c)-1))].filter(x=>x>=0&&x<4).slice(0,2);
// Player A plays on WASD, player B (on /12) on the arrows and the keys around them.
const ALT={W:'ArrowUp',S:'ArrowDown',A:'ArrowLeft',D:'ArrowRight',Q:'Semicolon',E:'Quote',Space:'Slash',LShiftKey:'ShiftRight',LControlKey:'Period'};
const mc=document.getElementById('main'),mx=mc.getContext('2d'),gc=document.getElementById('grid'),gx=gc.getContext('2d');
const ov=document.getElementById('ov'),toast=document.getElementById('toast');
let ws,held=new Set(),names=[],maps=[],replay=[],locked=false,loading=false;
const drivable=()=>seats.filter((p,i)=>!replay[i]);
function label(i){return 'player '+(seats[i]+1);}
function send(){if(ws&&ws.readyState==1)ws.send(JSON.stringify({keys:maps.map(m=>names.map(n=>held.has(m[n])?1:0))}));
 document.getElementById('keys').innerHTML=maps.map((m,i)=>replay[i]?'':`<span style="color:#aaa">${label(i)}:</span> `+
  names.map(n=>`<span class="k ${held.has(m[n])?'on':''}">${n.replace(/^L|Key$/g,'')}</span>`).join('')).join(' &nbsp; ');}
function overlay(){const canDrive=drivable().length>0;ov.style.display=(loading||(canDrive&&!locked))?'flex':'none';
 ov.innerHTML=loading?'Loading a new match…':'Click to take control<br><span style="font-size:14px;color:#ccc">Esc releases · a seat nobody controls is driven by the autopilot</span>';
 const c=document.getElementById('ctl');
 if(!canDrive){c.textContent='spectating: '+seats.map(p=>'player '+(p+1)).join(', ')+' replay the recorded match';c.style.color='#8cf';return;}
 c.textContent=locked?'controlling '+drivable().map(p=>'player '+(p+1)).join(' + ')+' · Esc to release':'not controlling (autopilot)';
 c.style.color=locked?'#e8a33a':'#999';}
function flash(t){toast.textContent=t;toast.style.display='block';clearTimeout(flash.h);flash.h=setTimeout(()=>toast.style.display='none',2500);}
document.getElementById('wrap').addEventListener('click',()=>{if(!locked&&drivable().length)mc.requestPointerLock();});
document.addEventListener('pointerlockchange',()=>{locked=document.pointerLockElement===mc;if(!locked){held.clear();send();}
 if(ws&&ws.readyState==1)ws.send(JSON.stringify({control:locked}));overlay();});
const bound=()=>new Set(maps.flatMap(m=>Object.values(m)));
addEventListener('keydown',e=>{if(!locked)return;if(bound().has(e.code)){e.preventDefault();if(!held.has(e.code)){held.add(e.code);send();}}});
addEventListener('keyup',e=>{if(held.delete(e.code))send();});addEventListener('blur',()=>{held.clear();send();});
let n=0,t0=performance.now();
function connect(){ws=new WebSocket((location.protocol=='https:'?'wss://':'ws://')+location.host+'/'+seats.map(p=>p+1).join('')+'/ws');
 ws.binaryType='arraybuffer';
 ws.onopen=()=>{if(locked)ws.send(JSON.stringify({control:true}));};
 ws.onmessage=async ev=>{if(typeof ev.data=='string'){const m=JSON.parse(ev.data);
   if(m.keys){names=m.keys;replay=m.replay;maps=seats.map((p,i)=>{const o={};names.forEach((k,j)=>o[k]=i==0?m.codes[j]:ALT[k]);return o;});
     document.getElementById('help').textContent=seats.length>1?
      'player '+(seats[0]+1)+': W/S throttle · A/D steer · Space jump · Left Shift boost · Left Ctrl powerslide · Q/E air roll    |    player '+(seats[1]+1)+': arrows · / jump · Right Shift boost · . powerslide · ; and \' air roll':
      'W/S throttle · A/D steer · Space jump · Shift boost · Ctrl powerslide · Q/E air roll';
     overlay();send();}
   if(m.pong!==undefined){rtt=performance.now()-m.pong;return;}
   if(m.model)document.getElementById('model').textContent=m.model;if(m.status)document.getElementById('stat').textContent=m.status;
   if(m.event=='goal')flash('Goal! back to a new kickoff');if(m.event=='timeup')flash('Time up: starting a new match');if(m.event=='loading'){loading=true;overlay();}if(m.event=='ready'){loading=false;overlay();flash('New match: '+m.match);}return;}
  // uint8 n | n x uint32 lengths | [grid thumbnail, this page's seats' views]
  const dv=new DataView(ev.data),k=dv.getUint8(0);let o=1+4*k;const parts=[];
  for(let i=0;i<k;i++){const L=dv.getUint32(1+4*i,true);parts.push(createImageBitmap(new Blob([new Uint8Array(ev.data,o,L)],{type:'image/jpeg'})));o+=L;}
  q.push(await Promise.all(parts));
  while(q.length>3)q.shift().forEach(b=>b.close());};  // more than 3 queued: drop the oldest rather than fall behind
 ws.onclose=()=>{document.getElementById('fps').textContent='disconnected – retrying';setTimeout(connect,1500);};}
// Playout buffer: frames arrive in bursts over the network; show them one per 50 ms, a little faster
// while more than one is waiting so the buffer drains back to ~1 frame instead of adding lag.
let q=[],due=0,rtt=0;
function show(fr){const g=fr[0],w=fr[1].width,h=fr[1].height;
  if(mc.width!=w*seats.length){mc.width=w*seats.length;mc.height=h;gc.width=g.width;gc.height=g.height;}
  gx.drawImage(g,0,0);gx.strokeStyle='#e8a33a';gx.lineWidth=3;
  seats.forEach((p,i)=>{mx.drawImage(fr[1+i],i*w,0);
   gx.strokeRect((p%2)*g.width/2+1,Math.floor(p/2)*g.height/2+1,g.width/2-2,g.height/2-2);mx.fillStyle='rgba(0,0,0,.6)';mx.fillRect(i*w+8,8,120,28);mx.fillStyle='#e8a33a';mx.font='18px system-ui';mx.fillText(label(i),i*w+16,28);});
  fr.forEach(b=>b.close());n++;const t=performance.now();if(t-t0>1000){document.getElementById('fps').textContent=(n*1000/(t-t0)).toFixed(1)+' fps · ping '+rtt.toFixed(0)+' ms';n=0;t0=t;}}
function tick(now){if(q.length&&now>=due){show(q.shift());due=Math.max(due+(q.length>1?40:50),now-25);}requestAnimationFrame(tick);}
requestAnimationFrame(tick);
setInterval(()=>{if(ws&&ws.readyState==1)ws.send(JSON.stringify({ping:performance.now()}));},2000);
document.getElementById('reset').onclick=e=>{e.stopPropagation();if(ws&&ws.readyState==1){ws.send(JSON.stringify({reset:1}));loading=true;overlay();}};
overlay();connect();
</script></body></html>"""


class Game:
    """One running match: the rolling latent/state windows, the KV cache and the action log."""

    def __init__(self, model, cfg, args, device):
        from donk.world_model.actions_config import ActionTensors
        from donk.world_model.config import WorldModelInferenceConfig

        self.model, self.cfg, self.args, self.device = model, cfg, args, device
        self.swm = model.single_world_model
        self.P = int(model.n_players)
        self.atd = int(self.swm.action_temporal_downsampling)
        self.off = int(self.swm.action_window_offset)
        self.n_ctx = int(self.swm.n_context_latents)
        self.W = self.n_ctx + 1
        self.keys_names = list(model.config.actions.valid_keys)
        self.ActionTensors = ActionTensors
        self.inf = WorldModelInferenceConfig(
            n_diffusion_steps=args.steps, noise_level=args.noise_level, schedule_type=args.schedule
        )


        self.replay_seats = {int(x) - 1 for x in args.replay_seats.split(",") if x}
        self.keys = np.zeros((self.P, len(self.keys_names)), dtype=np.int32)
        self.controlled = [0] * self.P
        self._w = self.keys_names.index("W")
        self.lock = threading.Lock()
        self._loader_iter = None

    def _next_clip(self):
        """The next opening: the prefetched one if a prefetch ran, else read now."""
        if getattr(self, "_prefetch", None) is not None:
            self._prefetch.join()
            got, self._prefetch = self._prefetched, None
            if got is not None:
                return got
        return self._fetch_clip()

    def _fetch_clip(self):
        from scripts.eval_world_model_offline import _build_loader

        if self._loader_iter is None:
            from omegaconf import open_dict


            extra = self.args.record_frames if self.replay_seats else 0
            clip_len = self.swm.latents_to_frames(self.n_ctx) + extra
            with open_dict(self.cfg):
                self.cfg.dataloader.num_workers = 1
            loader = _build_loader(self.cfg, self.model, clip_len=clip_len, batch_size=1,
                                   seed=self.args.seed, long_eval=True)
            self._loader_iter = iter(loader)
        batch, meta = next(self._loader_iter)
        return batch, meta

    def prefetch(self) -> None:
        """Read the next opening in the background, so "new match" does not wait on the dataset."""
        def work():
            try:
                self._prefetched = self._fetch_clip()
            except Exception:
                self._prefetched = None
        self._prefetched = None
        self._prefetch = threading.Thread(target=work, daemon=True)
        self._prefetch.start()

    @torch.no_grad()
    def reset(self):
        """Seed a new match from the next held-out clip."""
        swm, P = self.swm, self.P
        batch, meta = self._next_clip()
        fps = swm.config.video.fps
        ctx_f = swm.latents_to_frames(self.n_ctx)

        start_s = int(getattr(meta[0], "clip_id", 0)) / fps
        self.match = f"{meta[0].match_id[:19]} at {int(start_s // 60)}:{int(start_s % 60):02d}"

        self.recorded = batch.actions.key_presses[:, ctx_f:].cpu().numpy().astype(np.int32)
        b = batch.slice_time(0, ctx_f, fps=fps)
        swm.codec.preprocess_batch(b)
        b = b.to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_flat = swm.encode_video(b).clone()
        self.z = rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=P)[:, : self.n_ctx]
        self.s = None
        if swm.state_dim is not None:
            self.s = swm.state_targets(b, n_latents=self.n_ctx, physics=self.model.canonical_physics(b))

        self.acts = b.actions.key_presses.cpu().numpy().astype(np.int32)
        self.cache = None
        self.k = 0
        self.view_dist: list[float] = []
        self.rec_t = 0
        self.prefetch()

    def context_tail(self) -> torch.Tensor:
        """The newest context latents per player ``(P, t, h, w, c)``, to seed the decoder's history."""
        return rearrange(self.z[:, -self.args.decode_context :], "b t (p h) w c -> (b p) t h w c", p=self.P)

    def set_keys(self, player: int, vals):
        with self.lock:
            self.keys[player] = np.asarray(vals, dtype=np.int32)[: len(self.keys_names)]

    def control(self, player: int, delta: int):
        with self.lock:
            self.controlled[player] = max(0, self.controlled[player] + delta)
            if self.controlled[player] == 0:
                self.keys[player] = 0

    def autopilot(self, player: int, frame: int) -> np.ndarray:
        """Throttle on for 2 s, off for 1 s, seats out of phase: a car that keeps driving."""
        k = np.zeros(len(self.keys_names), dtype=np.int32)
        period, on = 3 * 20, 2 * 20
        if (frame + player * period // 2) % period < on:
            k[self._w] = 1
        return k

    def _append_actions(self):
        """Actions for the frames of the latent about to be generated."""
        with self.lock:
            keys, controlled = self.keys.copy(), list(self.controlled)
        new = np.zeros((self.P, self.atd, len(self.keys_names)), dtype=np.int32)
        for f in range(self.atd):
            for p in range(self.P):
                if p in self.replay_seats and self.recorded.shape[1] > 0:
                    new[p, f] = self.recorded[p, self.rec_t % self.recorded.shape[1]]
                elif controlled[p]:
                    new[p, f] = keys[p]
                else:
                    new[p, f] = self.autopilot(p, self.rec_t)
            self.rec_t += 1
        self.acts = np.concatenate([self.acts, new], axis=1)

    @torch.no_grad()
    def denoise(self) -> torch.Tensor:
        """Generate one latent; return it per player ``(P, 1, h, w, c)`` (normalized tokens)."""
        swm, P, k, W = self.swm, self.P, self.k, self.W
        self._append_actions()
        a0, a1 = k * self.atd + self.off, (k + W - 1) * self.atd + self.off
        acts = self.ActionTensors(config=self.model.config.actions, batch_size=P)
        kp = torch.from_numpy(self.acts[:, a0:a1]).to(torch.int32)
        acts.key_presses = kp
        acts.mouse_movements = torch.zeros((P, kp.shape[1], 2), dtype=torch.float32)
        acts.game_mouse_sensitivity = torch.full((P,), float("nan"), dtype=torch.float32)
        z_win = torch.cat([self.z, torch.randn_like(self.z[:, :1])], dim=1)
        s_win = torch.cat([self.s, torch.randn_like(self.s[:, :1])], dim=1) if self.s is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a_flat = swm.action_encoder(acts.to(self.device)).clone()
            current_a = self.model._combine_player_actions(a_flat)
            out = swm.denoise_streaming(
                z_win, current_a,
                n_diffusion_steps=self.inf.n_diffusion_steps, noise_level=self.inf.noise_level,
                streaming_kv_caches=self.cache, schedule_type=self.inf.schedule_type,
                use_flow_map_step=self.inf.use_flow_map_step, n_sink_latents=self.inf.n_sink_latents,
                s_t=s_win,
            )
        if s_win is not None:
            denoised, self.cache, den_s = out
            self.s = den_s[:, 1:]
        else:
            denoised, self.cache = out
        self.z = denoised[:, 1:]
        self.k += 1
        new = rearrange(denoised[:, -1:], "b t (p h) w c -> (b p) t h w c", p=P)
        f = new.float().flatten(1)
        d = torch.cdist(f, f)
        self.view_dist = (self.view_dist + [d.sum().item() / (P * (P - 1))])[-self.args.replay_window :]
        return new

    def in_replay(self) -> bool:
        """Whether the four views have shown nearly one picture for the last second: a goal replay."""
        w = self.view_dist
        return len(w) == self.args.replay_window and sum(w) / len(w) < self.args.replay_dist


class Decoder:
    """Latents -> the 2x2 frame grid, optionally on its own GPU."""

    def __init__(self, swm, device: torch.device, context: int, atd: int, compile_: bool):
        import copy

        self.swm, self.device, self.context, self.atd = swm, device, context, atd
        same = device == swm.device if hasattr(swm, "device") else False
        self.codec = swm.codec if same else copy.deepcopy(swm.codec).to(device).eval()
        self._decode = torch.compile(self.codec.decode, dynamic=False) if compile_ else self.codec.decode
        self.hist = None

    def _raw(self, z: torch.Tensor) -> torch.Tensor:

        return self.swm.unnormalize_tokens(rearrange(z, "b t h w c -> b t c h w")).to(self.device)

    @torch.no_grad()
    def reset(self, tail: torch.Tensor) -> None:
        self.hist = self._raw(tail)

    @torch.no_grad()
    def decode(self, new: torch.Tensor) -> np.ndarray:
        """One new latent per player -> uint8 ``(atd, 2H, 2W, 3)``."""
        self.hist = torch.cat([self.hist, self._raw(new)], dim=1)[:, -self.context :]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vid = self._decode(self.hist)[:, -self.atd :] * 0.5 + 0.5
        vid = rearrange(vid.float().clamp(0, 1), "(r c) t ch h w -> t (r h) (c w) ch", r=2)
        return (vid * 255).round().to(torch.uint8).cpu().numpy()


def browser_code(name: str) -> str:
    """The ``KeyboardEvent.code`` a model key name is played with (``LShiftKey`` -> ``ShiftLeft``)."""
    n = name.lower().removesuffix("key")
    special = {"space": "Space", "lshift": "ShiftLeft", "shift": "ShiftLeft", "lcontrol": "ControlLeft",
               "lctrl": "ControlLeft", "ctrl": "ControlLeft", "control": "ControlLeft"}
    if n in special:
        return special[n]
    if len(n) == 1 and n.isalpha():
        return "Key" + n.upper()
    raise SystemExit(f"no browser key for model key {name!r}")


def decoder_process(ckpt: str, device: str, context: int, atd: int, compile_: bool, quality: int,
                    in_q, out_q) -> None:
    """Decoder on its own GPU AND its own interpreter."""
    from donk.inference.loading import load_world_model

    dev = torch.device(device)
    torch.cuda.set_device(dev)
    model, _ = load_world_model(Path(ckpt), device=dev)
    dec = Decoder(model.single_world_model, dev, context, atd, compile_)
    out_q.put(("ready", None, 0.0))
    while True:
        kind, z = in_q.get()
        if kind == "stop":
            return
        z = z.to(dev)
        if kind == "reset":
            dec.reset(z)
            continue
        t0 = time.time()
        frames = dec.decode(z)
        out_q.put(("frames", [encode_parts(f, quality) for f in frames], (time.time() - t0) * 1000))


class InlineDecoder:
    """Same interface as the decoder process, decoding synchronously in the caller (one GPU)."""

    def __init__(self, dec: "Decoder", quality: int):
        import queue

        self.dec, self.quality, self.out_q = dec, quality, queue.Queue(maxsize=1)

    def put(self, item) -> None:
        kind, z = item
        if kind == "reset":
            self.dec.reset(z.to(self.dec.device)); return
        t0 = time.time()
        frames = self.dec.decode(z.to(self.dec.device))
        self.out_q.put(("frames", [encode_parts(f, self.quality) for f in frames], (time.time() - t0) * 1000))


def encode_parts(grid: np.ndarray, quality: int) -> list[bytes]:
    """One 2x2 grid frame -> [half-size grid thumbnail, view 1, view 2, view 3, view 4] as JPEGs."""
    h, w = grid.shape[0] // 2, grid.shape[1] // 2
    views = [grid[r * h : (r + 1) * h, c * w : (c + 1) * w] for r in range(2) for c in range(2)]
    return [jpeg(grid[::2, ::2], quality)] + [jpeg(v, quality) for v in views]


def pack(parts: list[bytes]) -> bytes:
    """``uint8 n | n x uint32-le length | parts`` -- one WebSocket message per frame."""
    import struct

    return struct.pack(f"<B{len(parts)}I", len(parts), *map(len, parts)) + b"".join(parts)


def jpeg(frame: np.ndarray, quality: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="Model directory (model.safetensors + config.yaml) or .pth checkpoint")
    ap.add_argument("--codec", type=Path, default=None, help="Optional codec checkpoint/directory override")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Local Rocket League dataset root (containing test/index.json and test/*.tar) used to seed matches")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--steps", type=int, default=10, help="diffusion steps per latent (paper: 10)")
    ap.add_argument("--noise-level", type=float, default=0.2, help="context re-noise level (paper: 0.2)")
    ap.add_argument("--schedule", default="linear")
    ap.add_argument("--replay-seats", default="3,4",
                    help="seats (1-4) that always replay the recorded match; the rest are human seats "
                         "with an autopilot while nobody holds control")
    ap.add_argument("--record-frames", type=int, default=600, help="recorded inputs replayed (looped) on the replay seats")
    ap.add_argument("--decode-context", type=int, default=4, help="latents each decode sees")
    ap.add_argument("--context-frames", type=int, default=None,
                    help="shorter context than the model's own (e.g. 38 = the paper eval's); faster")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--label", default="")
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit, no server")
    ap.add_argument("--decode-device", default=None,
                    help="e.g. cuda:1 -- decode on a second GPU, concurrently with the next denoise")
    ap.add_argument("--compile", action="store_true", help="torch.compile the transformer and the decoder")
    ap.add_argument("--replay-dist", type=float, default=40,
                    help="new match when the views' mean latent distance stays below this (a goal replay); 0 = off")
    ap.add_argument("--replay-window", type=int, default=10, help="latents averaged for --replay-dist (10 = 1 s)")
    ap.add_argument("--max-match-s", type=float, default=180,
                    help="start a new match after this many generated seconds (0 = never)")
    ap.add_argument("--lookahead", type=float, default=2,
                    help="latents generated ahead of the one on screen; each one is 1/10 s more input lag. "
                         "x.5 = the next generation starts after a latent's first frame is shown, not before "
                         "(1.5: 50 ms less lag than 2, with room for denoise + decode up to 150 ms)")
    args = ap.parse_args()

    from aiohttp import WSMsgType, web

    from donk.inference.loading import load_world_model
    from scripts.eval_world_model_offline import load_run_config

    device = torch.device("cuda")
    ckpt = Path(args.checkpoint)
    cfg = load_run_config(ckpt)
    if args.data_dir is not None:
        from omegaconf import open_dict

        data_root = args.data_dir.resolve()
        test_idx = data_root / "test" if (data_root / "test").is_dir() else data_root
        with open_dict(cfg):
            cfg.dataset.test_index = str(test_idx)
            cfg.dataset.shard_root = str(data_root)
    model, _ = load_world_model(ckpt, device=device, codec_path=args.codec)
    model = model.eval()
    if int(getattr(model, "n_players", 1)) != 4:
        raise SystemExit("this page lays out four views; the checkpoint is not the 4-player model")
    if args.context_frames:
        model.set_inference_context(args.context_frames)
    swm = model.single_world_model
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        swm.world_model.forward = torch.compile(swm.world_model.forward, dynamic=False)
    game = Game(model, cfg, args, device)
    [browser_code(k) for k in game.keys_names]
    if args.decode_device:
        import torch.multiprocessing as tmp

        mp = tmp.get_context("spawn")


        in_q, out_q = mp.Queue(maxsize=1), mp.Queue(maxsize=1)
        proc = mp.Process(target=decoder_process, daemon=True,
                          args=(str(ckpt), args.decode_device, args.decode_context, game.atd, args.compile,
                                args.jpeg_quality, in_q, out_q))
        proc.start()
        if out_q.get()[0] != "ready":
            raise SystemExit("decoder process did not start")
        pipe_put, results = in_q.put, out_q
    else:
        inline = InlineDecoder(Decoder(swm, device, args.decode_context, game.atd, args.compile), args.jpeg_quality)
        pipe_put, results = inline.put, inline.out_q
    game.reset(); pipe_put(("reset", game.context_tail().cpu()))
    print(f"keys {game.keys_names}; window {game.W} latents; atd {game.atd}; state stream "
          f"{'on' if game.s is not None else 'off'}; decode on {args.decode_device or device}; "
          f"compile {args.compile}; seeded from {game.match}", flush=True)

    def run_steps(n: int) -> float:
        """n denoise steps fed through the decode pipe; seconds per step once both ends are busy."""
        done = {"n": 0}
        def drain():
            while done["n"] < n:
                if results.get()[0] == "frames":
                    done["n"] += 1
        th = threading.Thread(target=drain); th.start()
        t0 = time.time()
        for _ in range(n):
            pipe_put(("latent", game.denoise().cpu()))
        th.join()
        return (time.time() - t0) / n

    if args.compile:
        t0 = time.time(); run_steps(25)
        game.reset(); pipe_put(("reset", game.context_tail().cpu()))
        print(f"warmed up in {time.time() - t0:.0f}s", flush=True)

    if args.bench:
        run_steps(3)
        dt = run_steps(args.bench)
        print(f"BENCH steps={args.steps} decode={args.decode_device or 'same'} compile={args.compile}: "
              f"{dt*1000:.0f} ms per latent = {game.atd / dt:.1f} frames/s "
              f"(real time is {model.config.video.fps})", flush=True)
        return 0

    label = args.label or (ckpt.name if ckpt.is_dir() else f"{ckpt.parent.parent.name} @ {ckpt.parent.name}")
    clients: dict = {}
    state = {"reset": False}
    loop_ref: dict = {}

    stats = {"denoise_ms": 0.0, "decode_ms": 0.0, "lag_ms": 0.0}


    import math

    credits = threading.Semaphore(max(1, math.ceil(args.lookahead)))
    release_after_first = args.lookahead != math.ceil(args.lookahead)
    import collections

    max_match_latents = round(args.max_match_s * model.config.video.fps / game.atd) if args.max_match_s > 0 else 0
    sampled_at: collections.deque = collections.deque()

    def broadcast(obj) -> None:
        loop = loop_ref.get("loop")
        if loop:
            msg = json.dumps(obj)
            for ws in list(clients):
                asyncio.run_coroutine_threadsafe(ws.send_str(msg), loop)

    def denoiser():
        while True:


            if args.replay_dist > 0 and game.in_replay():
                print(f"replay at step {game.k}; new match", flush=True)
                broadcast({"event": "goal"})
                state["reset"] = True
            elif max_match_latents and game.k >= max_match_latents:
                print(f"match reached {args.max_match_s:.0f} s; new match", flush=True)
                broadcast({"event": "timeup"})
                state["reset"] = True
            if state["reset"]:
                state["reset"] = False
                broadcast({"event": "loading"})
                game.reset()
                pipe_put(("reset", game.context_tail().cpu()))
                broadcast({"event": "ready", "match": game.match})
            credits.acquire()
            t0 = time.time()
            lat = game.denoise().cpu()
            stats["denoise_ms"] = (time.time() - t0) * 1000
            sampled_at.append(t0)
            pipe_put(("latent", lat))

    def presenter():
        fps = model.config.video.fps
        t_prev = time.time()
        while True:
            kind, jpegs, ms = results.get()
            if kind != "frames":
                continue
            stats["decode_ms"] = ms
            loop = loop_ref.get("loop")
            if sampled_at:
                lag = (time.time() - sampled_at.popleft()) * 1000
                stats["lag_ms"] = 0.9 * stats["lag_ms"] + 0.1 * lag if stats["lag_ms"] else lag
            if not release_after_first:
                credits.release()
            for i, parts in enumerate(jpegs):

                wait = 1.0 / fps - (time.time() - t_prev)
                if wait > 0:
                    time.sleep(wait)
                t_prev = time.time()
                if loop:
                    for ws, seats in list(clients.items()):
                        data = pack([parts[0]] + [parts[1 + p] for p in seats])
                        asyncio.run_coroutine_threadsafe(ws.send_bytes(data), loop)
                if i == 0 and release_after_first:
                    credits.release()
            if loop and time.time() - stats.get("sent", 0) > 1.0:
                stats["sent"] = time.time()
                msg = json.dumps({"status": f"denoise {stats['denoise_ms']:.0f} ms · decode {stats['decode_ms']:.0f} ms"
                                            f" per {game.atd} frames · keys→sent {stats['lag_ms']:.0f} ms"
                                            f" (real time {fps} fps) · {game.match}"})
                for ws in list(clients):
                    asyncio.run_coroutine_threadsafe(ws.send_str(msg), loop)

    async def index(request):
        if "seats" not in request.match_info:
            raise web.HTTPFound("/1")
        return web.Response(text=PAGE, content_type="text/html")

    async def ws_handler(request):
        ws = web.WebSocketResponse(max_msg_size=1 << 20)
        await ws.prepare(request)
        loop_ref["loop"] = asyncio.get_running_loop()
        seats = list(dict.fromkeys(int(c) - 1 for c in request.match_info["seats"]))[:2]
        replay = [p in game.replay_seats for p in seats]
        await ws.send_str(json.dumps({"keys": game.keys_names, "codes": [browser_code(k) for k in game.keys_names],
                                      "model": label, "seats": seats, "replay": replay}))
        clients[ws] = seats
        mine = [p for p, r in zip(seats, replay) if not r]
        holding = False
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    if "ping" in m:
                        await ws.send_str(json.dumps({"pong": m["ping"]}))
                        continue
                    if "control" in m and bool(m["control"]) != holding and mine:
                        holding = bool(m["control"])
                        for p in mine:
                            game.control(p, +1 if holding else -1)
                    if "keys" in m and holding:
                        for p, r, k in zip(seats, replay, m["keys"]):
                            if not r:
                                game.set_keys(p, k)
                    if m.get("reset"):
                        state["reset"] = True
        finally:
            clients.pop(ws, None)
            if holding:
                for p in mine:
                    game.control(p, -1)
        return ws

    threading.Thread(target=denoiser, daemon=True).start()
    threading.Thread(target=presenter, daemon=True).start()
    app = web.Application()
    app.add_routes([web.get("/", index), web.get(r"/{seats:[1-4]{1,2}}", index),
                    web.get(r"/{seats:[1-4]{1,2}}/ws", ws_handler)])
    print(f"serving {label} on :{args.port}", flush=True)
    web.run_app(app, host="0.0.0.0", port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
