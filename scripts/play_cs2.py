"""Play the CS2 two-player world model in a browser."""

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


CS2_CODES = {"forward": "KeyW", "back": "KeyS", "move_left": "KeyA", "move_right": "KeyD", "jump": "Space",
             "speed": "ShiftLeft", "duck": "KeyC", "use": "KeyE", "reload": "KeyR", "score": "Tab",
             "attack": "Mouse0", "attack2": "Mouse2", "look_at_weapon": "KeyF"}

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>DONK CS2 play</title>
<style>body{background:#111;color:#ddd;font:14px system-ui;margin:0;display:flex;flex-direction:column;align-items:center}
#bar{padding:8px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}#main{max-width:98vw;max-height:70vh;display:block;cursor:pointer}
#grid{width:520px;margin-top:6px;opacity:.9}.k{display:inline-block;min-width:26px;padding:1px 4px;margin:1px;border:1px solid #555;border-radius:4px;text-align:center;font-size:12px}
.on{background:#e8a33a;color:#000;border-color:#e8a33a}button{background:#333;color:#ddd;border:1px solid #666;padding:4px 10px;border-radius:4px}
a{color:#8cf}#help{padding:6px;color:#999;max-width:1100px;text-align:center}</style></head><body>
<div id="bar"><b>DONK · CS2</b><span id="model"></span><span id="ctl" style="color:#999"></span><span id="fps" style="min-width:90px">connecting…</span>
<span id="stat" style="color:#999"></span><button id="reset">new round</button>
<span>pages: <a href="/1">player 1</a> <a href="/2">player 2</a></span></div>
<div id="keys"></div>
<div id="wrap" style="position:relative;display:inline-block"><canvas id="main"></canvas>
<div id="ov" style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.55);
font-size:22px;color:#fff;cursor:pointer;text-align:center"></div>
<div id="toast" style="position:absolute;left:50%;top:12px;transform:translateX(-50%);background:rgba(232,163,58,.95);color:#000;
padding:4px 12px;border-radius:4px;display:none"></div></div><canvas id="grid"></canvas>
<div id="help">Click to take control · WASD move · mouse look · left / right click fire · Space jump · Shift walk · C crouch · E use · R reload · Esc releases<br>
a player nobody controls replays the recorded round</div>
<script>
const seat=Math.min(1,Math.max(0,parseInt((location.pathname.split('/')[1]||'1'))-1));
const mc=document.getElementById('main'),mx=mc.getContext('2d'),gc=document.getElementById('grid'),gx=gc.getContext('2d');
const ov=document.getElementById('ov'),toast=document.getElementById('toast');
let ws,held=new Set(),names=[],codes=[],locked=false,loading=false,fps=30,mdx=0,mdy=0;
function sendKeys(){if(ws&&ws.readyState==1)ws.send(JSON.stringify({keys:[names.map((n,j)=>held.has(codes[j])?1:0)]}));
 document.getElementById('keys').innerHTML=names.map((n,j)=>codes[j]?`<span class="k ${held.has(codes[j])?'on':''}">${n}</span>`:'').join('');}
function overlay(){ov.style.display=(loading||!locked)?'flex':'none';
 ov.innerHTML=loading?'Loading a new round…':'Click to play player '+(seat+1)+'<br><span style="font-size:14px;color:#ccc">mouse look · Esc releases · nobody playing = recorded replay</span>';
 const c=document.getElementById('ctl');c.textContent=locked?'controlling player '+(seat+1)+' · Esc to release':'not controlling (replay)';c.style.color=locked?'#e8a33a':'#999';}
function flash(t){toast.textContent=t;toast.style.display='block';clearTimeout(flash.h);flash.h=setTimeout(()=>toast.style.display='none',2500);}
document.getElementById('wrap').addEventListener('click',()=>{if(!locked)mc.requestPointerLock({unadjustedMovement:true}).catch(()=>mc.requestPointerLock());});
document.addEventListener('pointerlockchange',()=>{locked=document.pointerLockElement===mc;if(!locked){held.clear();sendKeys();}
 if(ws&&ws.readyState==1)ws.send(JSON.stringify({control:locked}));overlay();});
addEventListener('keydown',e=>{if(!locked)return;if(codes.includes(e.code)){e.preventDefault();if(!held.has(e.code)){held.add(e.code);sendKeys();}}});
addEventListener('keyup',e=>{if(held.delete(e.code))sendKeys();});addEventListener('blur',()=>{held.clear();sendKeys();});
mc.addEventListener('contextmenu',e=>e.preventDefault());
addEventListener('mousedown',e=>{if(!locked)return;const c='Mouse'+e.button;if(codes.includes(c)){e.preventDefault();held.add(c);sendKeys();}});
addEventListener('mouseup',e=>{const c='Mouse'+e.button;if(held.delete(c))sendKeys();});
addEventListener('mousemove',e=>{if(locked){mdx+=e.movementX;mdy+=e.movementY;}});
setInterval(()=>{if((mdx||mdy)&&ws&&ws.readyState==1){ws.send(JSON.stringify({mouse:[mdx,mdy]}));mdx=0;mdy=0;}},16);
let n=0,t0=performance.now(),q=[],due=0,rtt=0;
function connect(){ws=new WebSocket((location.protocol=='https:'?'wss://':'ws://')+location.host+'/'+(seat+1)+'/ws');
 ws.binaryType='arraybuffer';
 ws.onopen=()=>{if(locked)ws.send(JSON.stringify({control:true}));};
 ws.onmessage=async ev=>{if(typeof ev.data=='string'){const m=JSON.parse(ev.data);
   if(m.keys){names=m.keys;codes=m.codes;fps=m.fps||30;overlay();sendKeys();}
   if(m.pong!==undefined){rtt=performance.now()-m.pong;return;}
   if(m.model)document.getElementById('model').textContent=m.model;if(m.status)document.getElementById('stat').textContent=m.status;
   if(m.event=='timeup')flash('Time up: starting a new round');if(m.event=='loading'){loading=true;overlay();}if(m.event=='ready'){loading=false;overlay();flash('New round: '+m.match);}return;}
  // uint8 n | n x uint32 lengths | [both views thumbnail, this page's view]
  const dv=new DataView(ev.data),k=dv.getUint8(0);let o=1+4*k;const parts=[];
  for(let i=0;i<k;i++){const L=dv.getUint32(1+4*i,true);parts.push(createImageBitmap(new Blob([new Uint8Array(ev.data,o,L)],{type:'image/jpeg'})));o+=L;}
  q.push(await Promise.all(parts));
  while(q.length>3)q.shift().forEach(b=>b.close());};
 ws.onclose=()=>{document.getElementById('fps').textContent='disconnected – retrying';setTimeout(connect,1500);};}
function show(fr){const g=fr[0],v=fr[1];
  if(mc.width!=v.width){mc.width=v.width;mc.height=v.height;gc.width=g.width;gc.height=g.height;}
  gx.drawImage(g,0,0);gx.strokeStyle='#e8a33a';gx.lineWidth=3;gx.strokeRect(seat*g.width/2+1,1,g.width/2-2,g.height-2);
  mx.drawImage(v,0,0);mx.fillStyle='rgba(0,0,0,.6)';mx.fillRect(8,8,120,28);mx.fillStyle='#e8a33a';mx.font='18px system-ui';mx.fillText('player '+(seat+1),16,28);
  fr.forEach(b=>b.close());n++;const t=performance.now();if(t-t0>1000){document.getElementById('fps').textContent=(n*1000/(t-t0)).toFixed(1)+' fps · ping '+rtt.toFixed(0)+' ms';n=0;t0=t;}}
// Playout buffer: one frame per 1000/fps ms, a little faster while more than one is waiting.
function tick(now){const p=1000/fps;if(q.length&&now>=due){show(q.shift());due=Math.max(due+(q.length>1?0.8*p:p),now-p/2);}requestAnimationFrame(tick);}
requestAnimationFrame(tick);
setInterval(()=>{if(ws&&ws.readyState==1)ws.send(JSON.stringify({ping:performance.now()}));},2000);
document.getElementById('reset').onclick=e=>{e.stopPropagation();if(ws&&ws.readyState==1){ws.send(JSON.stringify({reset:1}));loading=true;overlay();}};
overlay();connect();
</script></body></html>"""


class Game:
    """One running round: the rolling latent/state windows, the KV cache and the per-frame action logs."""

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
        K = len(self.keys_names)
        self.keys = np.zeros((self.P, K), dtype=np.int32)
        self.latched = np.zeros((self.P, K), dtype=np.int32)
        self.mouse = np.zeros((self.P, 2), dtype=np.float64)
        self.controlled = [0] * self.P
        self.lock = threading.Lock()
        self._loader_iter = None
        self._prefetch = None


    def _next_clip(self):
        if self._prefetch is not None:
            self._prefetch.join()
            got, self._prefetch = self._prefetched, None
            if got is not None:
                return got
        return self._fetch_clip()

    def _fetch_clip(self):
        from scripts.eval_world_model_offline import _build_loader

        if self._loader_iter is None:
            from omegaconf import open_dict

            clip_len = self.swm.latents_to_frames(self.n_ctx) + self.args.record_frames
            with open_dict(self.cfg):
                self.cfg.dataloader.num_workers = 1
            loader = _build_loader(self.cfg, self.model, clip_len=clip_len, batch_size=1,
                                   seed=self.args.seed, long_eval=False)
            self._loader_iter = iter(loader)
        return next(self._loader_iter)

    def prefetch(self) -> None:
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
        """Seed a new round from the next held-out window."""
        swm, P = self.swm, self.P
        batch, meta = self._next_clip()
        fps = swm.config.video.fps
        ctx_f = swm.latents_to_frames(self.n_ctx)
        m0 = meta[0]
        try:
            start_s = int(np.asarray(m0.frame_indices).reshape(-1)[0]) / fps
        except Exception:
            start_s = 0.0
        self.match = f"{str(getattr(m0, 'match_id', '?'))[:28]} at {int(start_s // 60)}:{int(start_s % 60):02d}"
        a = batch.actions
        wid = a._weapon_ids_or_zeros()

        self.rec_keys = a.key_presses[:, ctx_f:].cpu().numpy().astype(np.int32)
        self.rec_mouse = a.mouse_movements[:, ctx_f:].cpu().numpy().astype(np.float32)
        self.rec_weap = wid[:, ctx_f:].cpu().numpy().astype(np.int32)
        b = batch.slice_time(0, ctx_f, fps=fps)
        swm.codec.preprocess_batch(b)
        b = b.to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_flat = swm.encode_video(b).clone()
        self.z = rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=P)[:, : self.n_ctx]
        self.s = None
        if swm.state_dim is not None:
            self.s = swm.state_targets(b, n_latents=self.n_ctx, physics=self.model.canonical_physics(b))

        self.acts = a.key_presses[:, :ctx_f].cpu().numpy().astype(np.int32)
        self.mous = a.mouse_movements[:, :ctx_f].cpu().numpy().astype(np.float32)
        self.weap = wid[:, :ctx_f].cpu().numpy().astype(np.int32)
        self.hold_weapon = self.weap[:, -1].copy()
        self.cache = None
        self.k = 0
        self.rec_t = 0
        self.prefetch()

    def context_tail(self) -> torch.Tensor:
        return rearrange(self.z[:, -self.args.decode_context :], "b t (p h) w c -> (b p) t h w c", p=self.P)


    def set_keys(self, player: int, vals):
        v = np.asarray(vals, dtype=np.int32)[: len(self.keys_names)]
        with self.lock:
            self.keys[player, : len(v)] = v
            self.latched[player, : len(v)] |= v

    def add_mouse(self, player: int, dx: float, dy: float):
        with self.lock:
            self.mouse[player] += (float(dx), float(dy))

    def control(self, player: int, delta: int):
        with self.lock:
            self.controlled[player] = max(0, self.controlled[player] + delta)
            if self.controlled[player] == 0:
                self.keys[player] = 0
                self.latched[player] = 0
                self.mouse[player] = 0

    def _append_actions(self):
        """Actions for the frames of the latent about to be generated (atd frames, 1 for CS2)."""
        K, a = len(self.keys_names), self.args
        with self.lock:
            keys, latched, mouse, controlled = self.keys.copy(), self.latched.copy(), self.mouse.copy(), list(self.controlled)
            self.latched[:] = 0
            self.mouse[:] = 0
        nk = np.zeros((self.P, self.atd, K), dtype=np.int32)
        nm = np.zeros((self.P, self.atd, 2), dtype=np.float32)
        nw = np.zeros((self.P, self.atd), dtype=np.int32)
        T = self.rec_keys.shape[1]
        for f in range(self.atd):
            for p in range(self.P):
                if controlled[p]:
                    nk[p, f] = keys[p] | latched[p] if f == 0 else keys[p]
                    if f == 0:
                        nm[p, f, 0] = np.clip(-a.mouse_deg_per_px * mouse[p, 0], -a.max_yaw, a.max_yaw)
                        nm[p, f, 1] = np.clip(a.mouse_deg_per_px * mouse[p, 1], -a.max_pitch, a.max_pitch)
                    nw[p, f] = self.hold_weapon[p]
                elif T > 0:
                    t = self.rec_t % T
                    nk[p, f], nm[p, f], nw[p, f] = self.rec_keys[p, t], self.rec_mouse[p, t], self.rec_weap[p, t]
                else:
                    nw[p, f] = self.hold_weapon[p]
            self.rec_t += 1
        self.acts = np.concatenate([self.acts, nk], axis=1)
        self.mous = np.concatenate([self.mous, nm], axis=1)
        self.weap = np.concatenate([self.weap, nw], axis=1)

    @torch.no_grad()
    def denoise(self) -> torch.Tensor:
        """Generate one latent; return it per player ``(P, 1, h, w, c)`` (normalized tokens)."""
        swm, P, k, W = self.swm, self.P, self.k, self.W
        self._append_actions()
        a0, a1 = k * self.atd + self.off, (k + W - 1) * self.atd + self.off
        acts = self.ActionTensors(config=self.model.config.actions, batch_size=P)
        acts.key_presses = torch.from_numpy(self.acts[:, a0:a1]).to(torch.int32)
        acts.mouse_movements = torch.from_numpy(self.mous[:, a0:a1]).to(torch.float32)
        acts.weapon_ids = torch.from_numpy(self.weap[:, a0:a1]).to(torch.int32)
        acts.game_mouse_sensitivity = torch.full((P,), float("nan"), dtype=torch.float32)
        if self.args.debug_actions and k % 30 == 0:
            mm = acts.mouse_movements[:, -10:].abs().mean(dim=(1, 2)).tolist()
            print(f"step {k} controlled {self.controlled} |mouse| last10 {[round(x, 2) for x in mm]} "
                  f"keys last10 {acts.key_presses[:, -10:].sum(dim=(1, 2)).tolist()} weap {acts.weapon_ids[:, -1].tolist()}", flush=True)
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
        return rearrange(denoised[:, -1:], "b t (p h) w c -> (b p) t h w c", p=P)


class Decoder:
    """Latents -> the views side by side (downscaled by ``scale``), optionally on its own GPU."""

    def __init__(self, swm, device: torch.device, context: int, atd: int, compile_: bool, scale: float):
        import copy

        self.swm, self.device, self.context, self.atd, self.scale = swm, device, context, atd, scale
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
        """One new latent per player -> uint8 ``(atd, H, P*W, 3)``."""
        import torch.nn.functional as F

        self.hist = torch.cat([self.hist, self._raw(new)], dim=1)[:, -self.context :]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vid = self._decode(self.hist)[:, -self.atd :] * 0.5 + 0.5
        vid = vid.float().clamp(0, 1)
        if self.scale != 1:
            p, t = vid.shape[:2]
            vid = F.interpolate(vid.flatten(0, 1), scale_factor=self.scale, mode="bilinear", antialias=True,
                                align_corners=False).unflatten(0, (p, t)).clamp(0, 1)
        vid = rearrange(vid, "p t ch h w -> t h (p w) ch")
        return (vid * 255).round().to(torch.uint8).cpu().numpy()


def decoder_process(ckpt: str, device: str, context: int, atd: int, compile_: bool, quality: int, scale: float,
                    P: int, in_q, out_q) -> None:
    """Decoder on its own GPU and its own interpreter (both loops are Python-launch bound; see play_server.py)."""
    from donk.inference.loading import load_world_model

    dev = torch.device(device)
    torch.cuda.set_device(dev)
    model, _ = load_world_model(Path(ckpt), device=dev)
    dec = Decoder(model.single_world_model, dev, context, atd, compile_, scale)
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
        out_q.put(("frames", [encode_parts(f, quality, P) for f in frames], (time.time() - t0) * 1000))


class InlineDecoder:
    def __init__(self, dec: "Decoder", quality: int, P: int):
        import queue

        self.dec, self.quality, self.P, self.out_q = dec, quality, P, queue.Queue(maxsize=1)

    def put(self, item) -> None:
        kind, z = item
        if kind == "reset":
            self.dec.reset(z.to(self.dec.device)); return
        t0 = time.time()
        frames = self.dec.decode(z.to(self.dec.device))
        self.out_q.put(("frames", [encode_parts(f, self.quality, self.P) for f in frames], (time.time() - t0) * 1000))


def encode_parts(row: np.ndarray, quality: int, P: int) -> list[bytes]:
    """The views side by side -> [half-size thumbnail of all views, view 1, ..., view P] as JPEGs."""
    w = row.shape[1] // P
    return [jpeg(row[::2, ::2], quality)] + [jpeg(row[:, i * w : (i + 1) * w], quality) for i in range(P)]


def pack(parts: list[bytes]) -> bytes:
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
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--steps", type=int, default=1, help="diffusion steps per latent")
    ap.add_argument("--noise-level", type=float, default=0.2, help="context re-noise level (eval: 0.2)")
    ap.add_argument("--schedule", default="linear")
    ap.add_argument("--record-frames", type=int, default=300, help="recorded inputs replayed (looped) on seats nobody controls")
    ap.add_argument("--decode-context", type=int, default=3, help="latents each decode sees")
    ap.add_argument("--context-frames", type=int, default=30, help="context length (the distillation rolled out with 31)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--jpeg-quality", type=int, default=75)
    ap.add_argument("--send-scale", type=float, default=0.5, help="frames sent at this fraction of 576x1024")
    ap.add_argument("--mouse-deg-per-px", type=float, default=0.07, help="view degrees per mouse pixel (CS2 sens ~3)")
    ap.add_argument("--max-yaw", type=float, default=45.0, help="per-frame yaw clamp, degrees")
    ap.add_argument("--max-pitch", type=float, default=10.0, help="per-frame pitch clamp, degrees")
    ap.add_argument("--label", default="")
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit, no server")
    ap.add_argument("--decode-device", default=None, help="e.g. cuda:1 -- decode on a second GPU")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--max-match-s", type=float, default=60, help="new round after this many generated seconds (0 = never)")
    ap.add_argument("--lookahead", type=float, default=2, help="latents generated ahead of the one on screen")
    ap.add_argument("--debug-actions", action="store_true", help="print the action window's mouse / keys every 30 steps")
    args = ap.parse_args()

    from aiohttp import WSMsgType, web

    from donk.inference.loading import load_world_model
    from scripts.eval_world_model_offline import load_run_config

    device = torch.device("cuda")
    ckpt = Path(args.checkpoint)
    cfg = load_run_config(ckpt)
    model, _ = load_world_model(ckpt, device=device, codec_path=args.codec)
    model = model.eval()
    P = int(getattr(model, "n_players", 1))
    if P != 2:
        raise SystemExit(f"this page lays out two views; the checkpoint has {P} players")
    if args.context_frames:
        model.set_inference_context(args.context_frames)
    swm = model.single_world_model
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        swm.world_model.forward = torch.compile(swm.world_model.forward, dynamic=False)
    game = Game(model, cfg, args, device)
    codes = [CS2_CODES.get(k, "") for k in game.keys_names]
    if not any(codes):
        raise SystemExit(f"no browser keys for the model keys {game.keys_names}")
    if args.decode_device:
        import torch.multiprocessing as tmp

        mp = tmp.get_context("spawn")
        in_q, out_q = mp.Queue(maxsize=1), mp.Queue(maxsize=1)
        proc = mp.Process(target=decoder_process, daemon=True,
                          args=(str(ckpt), args.decode_device, args.decode_context, game.atd, args.compile,
                                args.jpeg_quality, args.send_scale, P, in_q, out_q))
        proc.start()
        if out_q.get()[0] != "ready":
            raise SystemExit("decoder process did not start")
        pipe_put, results = in_q.put, out_q
    else:
        inline = InlineDecoder(Decoder(swm, device, args.decode_context, game.atd, args.compile, args.send_scale),
                               args.jpeg_quality, P)
        pipe_put, results = inline.put, inline.out_q
    game.reset(); pipe_put(("reset", game.context_tail().cpu()))
    fps = model.config.video.fps
    print(f"keys {game.keys_names}; window {game.W} latents; atd {game.atd}; fps {fps}; state stream "
          f"{'on' if game.s is not None else 'off'}; decode on {args.decode_device or device}; "
          f"compile {args.compile}; seeded from {game.match}", flush=True)

    def run_steps(n: int) -> float:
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
        t_den = []
        for _ in range(10):
            t0 = time.time(); game.denoise().cpu(); t_den.append(time.time() - t0)
        game.reset(); pipe_put(("reset", game.context_tail().cpu()))
        dt = run_steps(args.bench)
        print(f"BENCH steps={args.steps} ctx={args.context_frames} decode={args.decode_device or 'same'} "
              f"compile={args.compile}: denoise alone {1000 * sorted(t_den)[5]:.0f} ms; pipelined {dt*1000:.0f} ms "
              f"per latent = {game.atd / dt:.1f} frames/s (real time is {fps})", flush=True)
        return 0

    label = args.label or f"{ckpt.parent.parent.name} @ {ckpt.parent.name}"
    clients: dict = {}
    state = {"reset": False}
    loop_ref: dict = {}
    stats = {"denoise_ms": 0.0, "decode_ms": 0.0, "lag_ms": 0.0}
    import collections
    import math

    credits = threading.Semaphore(max(1, math.ceil(args.lookahead)))
    release_after_first = args.lookahead != math.ceil(args.lookahead)
    max_match_latents = round(args.max_match_s * fps / game.atd) if args.max_match_s > 0 else 0
    sampled_at: collections.deque = collections.deque()

    def broadcast(obj) -> None:
        loop = loop_ref.get("loop")
        if loop:
            msg = json.dumps(obj)
            for ws in list(clients):
                asyncio.run_coroutine_threadsafe(ws.send_str(msg), loop)

    def denoiser():
        while True:
            if max_match_latents and game.k >= max_match_latents:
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
                    for ws, seat in list(clients.items()):
                        asyncio.run_coroutine_threadsafe(ws.send_bytes(pack([parts[0], parts[1 + seat]])), loop)
                if i == 0 and release_after_first:
                    credits.release()
            if loop and time.time() - stats.get("sent", 0) > 1.0:
                stats["sent"] = time.time()
                rate = 1000.0 / max(stats["denoise_ms"], stats["decode_ms"], 1e-3) * game.atd
                msg = json.dumps({"status": f"denoise {stats['denoise_ms']:.0f} ms · decode {stats['decode_ms']:.0f} ms"
                                            f" per frame · keys→sent {stats['lag_ms']:.0f} ms · ~{min(rate, fps):.0f} of"
                                            f" {fps} fps · {game.match}"})
                for ws in list(clients):
                    asyncio.run_coroutine_threadsafe(ws.send_str(msg), loop)

    async def index(request):
        if "seat" not in request.match_info:
            raise web.HTTPFound("/1")
        return web.Response(text=PAGE, content_type="text/html")

    async def ws_handler(request):
        ws = web.WebSocketResponse(max_msg_size=1 << 20)
        await ws.prepare(request)
        loop_ref["loop"] = asyncio.get_running_loop()
        seat = int(request.match_info["seat"]) - 1
        await ws.send_str(json.dumps({"keys": game.keys_names, "codes": codes, "fps": fps, "model": label, "seat": seat}))
        clients[ws] = seat
        holding = False
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                if "ping" in m:
                    await ws.send_str(json.dumps({"pong": m["ping"]}))
                    continue
                if "control" in m and bool(m["control"]) != holding:
                    holding = bool(m["control"])
                    game.control(seat, +1 if holding else -1)
                if holding and "keys" in m and m["keys"]:
                    game.set_keys(seat, m["keys"][0])
                if holding and "mouse" in m:
                    dx, dy = m["mouse"][:2]
                    game.add_mouse(seat, dx, dy)
                if m.get("reset"):
                    state["reset"] = True
        finally:
            clients.pop(ws, None)
            if holding:
                game.control(seat, -1)
        return ws

    threading.Thread(target=denoiser, daemon=True).start()
    threading.Thread(target=presenter, daemon=True).start()
    app = web.Application()
    app.add_routes([web.get("/", index), web.get(r"/{seat:[12]}", index), web.get(r"/{seat:[12]}/ws", ws_handler)])
    print(f"serving {label} on :{args.port}", flush=True)
    web.run_app(app, host="0.0.0.0", port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
