"""opd -- AnyFlow Stage-2 on-policy distribution matching (DMD) for the streaming world model."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Literal

import torch
from pydantic import BaseModel, Field
from einops import rearrange
from torch import Tensor

from donk.world_model.schedule import build_inference_schedule

logger = logging.getLogger(__name__)


class OpdConfig(BaseModel):
    """Stage-2 knobs. Defaults are the measured-feasible configuration."""

    enabled: bool = False

    rollout_frames: int = 4

    rollout_context: int | None = None

    rollout_frames_min: int | None = None

    cache_noise_level: float = 0.0

    grad_frames: int = 1
    ddp_wrap: bool = True

    segments: int = 3
    """Flow-map shortcut segments per frame (AnyFlow's three-segment backward simulation)."""

    detach_first_segment: bool = True
    schedule_type: str = "linear_quadratic"
    nfe_list: list[int] | None = None

    dmd_normalize: Literal["self", "anyflow"] = "self"
    cotrain_forward_kl: bool = True
    cotrain_window: int | None = None

    dmd_loss_weight: float = 1.0
    cotrain_loss_weight: float = 1.0

    discriminator_every: int = 1
    """Discriminator (fake-score) updates per generator step."""

    fake_score_from_teacher: bool = True
    score_window: int | None = None
    fake_score_generated_only: bool = True

    dmd_state_weight: float = 1.0

    traj_align_weight: float = 0.0
    traj_teacher_steps: int = 8
    traj_schedule_type: str = "linear_quadratic"

    readout_weight: float = 0.0
    readout_probe: str | None = None
    readout_start_step: int = 0
    """Turn the readout term on only from this step: on unreadable frames the probe reads noise."""

    grad_eps: float = Field(1e-6, description="Floor for the DMD gradient normaliser.")


def _no_sync(model) -> object:
    """``no_sync()`` when the module is DDP-wrapped, otherwise a no-op."""
    return model.no_sync() if hasattr(model, "no_sync") else nullcontext()


class OnPolicyDMD:
    """Owns the three models and runs one Stage-2 step."""

    def __init__(self, student, discriminator, teacher, config: OpdConfig, readout=None) -> None:
        """``readout`` = ``(probe, mean, std, fpl)`` from ``donk.eval.state_probe.load_state_probe``"""
        self.student, self.discriminator, self.teacher = student, discriminator, teacher
        self.config = config
        if config.score_window and config.cotrain_window and config.score_window != config.cotrain_window:
            raise ValueError(f"score_window {config.score_window} != cotrain_window {config.cotrain_window}: the "
                             "scores must be queried at the history length the fake score is trained on")
        if config.readout_weight > 0 and readout is None:
            raise ValueError("readout_weight > 0 needs the readout probe (OnPolicyDMD(..., readout=...))")
        self.readout = readout
        self.last_generated_state: Tensor | None = None
        self.raw_student = getattr(student, "module", student)
        self.raw_discriminator = getattr(discriminator, "module", discriminator)
        self.raw_teacher = getattr(teacher, "module", teacher)


        self.swm = getattr(self.raw_student, "single_world_model", self.raw_student)
        self.dwm = getattr(self.raw_discriminator, "single_world_model", self.raw_discriminator)
        self.twm = getattr(self.raw_teacher, "single_world_model", self.raw_teacher)
        if config.fake_score_generated_only and getattr(self.dwm.config, "anyflow_enabled", False):
            raise ValueError("fake_score_generated_only trains the fake score with plain flow matching "
                             "(diffusion_loss(clean_prefix=...)); this fake score is a flow-map model -- "
                             "build it from the teacher (fake_score_from_teacher) or turn the flag off")
        self.use_state = self.swm.state_dim is not None
        self.n_players = int(getattr(self.raw_student, "n_players", 1))
        if self.use_state and self.twm.state_dim is None:
            raise ValueError("the student carries the state stream but the teacher does not")


    def _autocast(self, cache_enabled: bool = True):
        """bf16 autocast."""
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=cache_enabled)

    def _shortcut_denoise(self, z_noise: Tensor, a_last: Tensor, kv: list, clean_past: Tensor | None,
                          checkpointing: bool, s_noise: Tensor | None = None,
                          clean_past_state: Tensor | None = None,
                          bounds: tuple[Tensor, int] | None = None) -> tuple[Tensor, Tensor | None]:
        """One frame through AnyFlow's three-segment shortcut. Zero re-noising between segments."""
        cfg = self.config
        device = z_noise.device
        if bounds is None:
            timesteps, grad_seg = build_inference_schedule(cfg.segments, device, cfg.schedule_type), 1
        else:
            timesteps, grad_seg = bounds
        z, s = z_noise, s_noise
        for i in range(len(timesteps) - 1):
            delta_t = timesteps[i + 1] - timesteps[i]
            tau = timesteps[i] * torch.ones((z.shape[0], 1, 1, 1, 1), device=device, dtype=z.dtype)
            tau_delta = self.swm.second_time(tau, delta_t)


            detached = i < grad_seg and cfg.detach_first_segment
            skw = {}
            if self.use_state:
                skw = dict(state_t=s, clean_past_state=clean_past_state, return_state=True)
            with torch.no_grad() if detached else nullcontext():
                out = self.swm.world_model(
                    z, a_last, tau, tau_delta=tau_delta, kv_caches=kv, clean_past=clean_past,


                    activation_checkpointing=checkpointing and not detached,
                    **skw,
                )
            v, vs = out if self.use_state else (out, None)
            z = z + delta_t * v
            if vs is not None:
                s = s + delta_t * vs
        return z, s

    def _segment_bounds(self, train_step: int, device) -> tuple[Tensor, int] | None:
        """``(boundaries, index of the gradient segment)`` for this step, or None for the fixed path."""
        cfg = self.config
        if not cfg.nfe_list:
            return None
        gen = torch.Generator().manual_seed(1_000_003 + train_step)
        n = int(cfg.nfe_list[int(torch.randint(len(cfg.nfe_list), (1,), generator=gen))])
        k = int(torch.randint(n, (1,), generator=gen))
        ts = build_inference_schedule(n, device, cfg.schedule_type)
        points = [ts[0]] + ([ts[k]] if k > 0 else []) + [ts[k + 1]] + ([ts[n]] if k + 1 < n else [])
        return torch.stack(points), (1 if k > 0 else 0)

    def _score(self, model, z_in: Tensor, a: Tensor, tau_in: Tensor, clean_past: Tensor | None,
               s_in: Tensor | None, clean_past_state: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """A whole-window no-grad score forward, in the model's own dtype; ``(v, v_state)``."""
        wm = model.world_model
        td = next(wm.parameters()).dtype
        c = lambda x: None if x is None else x.to(td)
        skw = {}
        if self.use_state:
            skw = dict(state_t=c(s_in), clean_past_state=c(clean_past_state), return_state=True)


        tau_delta = model.second_time(tau_in.float(), 0.0)
        out = wm(z_in.to(td), a.to(td), tau_in.float(), tau_delta=tau_delta, clean_past=c(clean_past), **skw)
        return out if self.use_state else (out, None)

    def _dmd_gradient(self, frame: Tensor, window: Tensor, a: Tensor, s_frame: Tensor | None = None,
                      s_window: Tensor | None = None, a_real: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """``s_fake - s_real`` on the generated frame, normalised."""
        with torch.no_grad():
            b = frame.shape[0]
            tau = torch.rand((b, 1, 1, 1, 1), device=frame.device)
            noisy = tau * frame.detach() + (1 - tau) * torch.randn_like(frame)
            z_in = torch.cat([window[:, 1:], noisy], dim=1)
            tau_in = torch.cat(
                [torch.ones((b, z_in.shape[1] - 1, 1, 1, 1), device=frame.device), tau], dim=1
            )

            clean_past = window if self.swm.config.use_clean_past else None
            s_in = past_s = None
            if self.use_state:
                ts = tau.reshape(b, 1, 1)
                noisy_s = ts * s_frame.detach() + (1 - ts) * torch.randn_like(s_frame)
                s_in = torch.cat([s_window[:, 1:], noisy_s], dim=1)
                past_s = s_window if self.swm.config.use_clean_past else None
            f_v, f_s = self._score(self.dwm, z_in, a, tau_in, clean_past, s_in, past_s)
            a_r = a if a_real is None else a_real
            r_v, r_s = self._score(self.twm, z_in, a_r, tau_in, clean_past, s_in, past_s)
            if self.config.dmd_normalize == "anyflow":
                grad = self._x0_gradient(frame, noisy, tau, f_v[:, -1:], r_v[:, -1:])
                grad_s = None
                if self.use_state:
                    grad_s = self._x0_gradient(s_frame, noisy_s, ts, f_s[:, -1:], r_s[:, -1:])
                return grad, grad_s
            grad = f_v[:, -1:].float() - r_v[:, -1:].float()
            grad = grad / grad.abs().mean().clamp_min(self.config.grad_eps)
            grad_s = None
            if self.use_state:
                grad_s = f_s[:, -1:].float() - r_s[:, -1:].float()
                grad_s = grad_s / grad_s.abs().mean().clamp_min(self.config.grad_eps)
            return grad, grad_s

    def _x0_gradient(self, x: Tensor, x_t: Tensor, tau: Tensor, v_fake: Tensor, v_real: Tensor) -> Tensor:
        """DMD gradient: denoised-estimate difference normalized by distance to teacher estimate."""
        b = x.shape[0]
        w = (1.0 - tau.float()).reshape(b, *([1] * (x.dim() - 1)))
        x0_fake = x_t.float() + w * v_fake.float()
        x0_real = x_t.float() + w * v_real.float()
        dims = tuple(range(1, x.dim()))
        norm = (x.detach().float() - x0_real).abs().mean(dim=dims, keepdim=True)
        return (x0_fake - x0_real) / norm.clamp_min(self.config.grad_eps)

    def _teacher_endpoint(self, z_noise: Tensor, s_noise: Tensor, window: Tensor, s_window: Tensor,
                          a: Tensor) -> tuple[Tensor, Tensor]:
        """The frozen teacher's ODE from the student's own starting noise, over the student's history."""
        cfg = self.config
        with torch.no_grad():
            b = z_noise.shape[0]
            ts = build_inference_schedule(cfg.traj_teacher_steps, z_noise.device, cfg.traj_schedule_type)
            z, s = z_noise.float(), s_noise.float()
            clean_past = window if self.swm.config.use_clean_past else None
            past_s = s_window if self.swm.config.use_clean_past else None
            for i in range(cfg.traj_teacher_steps):
                tau = ts[i] * torch.ones((b, 1, 1, 1, 1), device=z.device)
                z_in = torch.cat([window[:, 1:], z], dim=1)
                s_in = torch.cat([s_window[:, 1:], s], dim=1)
                tau_in = torch.cat([torch.ones((b, z_in.shape[1] - 1, 1, 1, 1), device=z.device), tau], dim=1)
                v, vs = self._score(self.twm, z_in, a, tau_in, clean_past, s_in, past_s)
                dt = ts[i + 1] - ts[i]
                z = z + dt * v[:, -1:].float()
                s = s + dt * vs[:, -1:].float()
            return z, s

    def _readout_loss(self, frame: Tensor, s_frame: Tensor) -> Tensor:
        """Probe(generated frame) vs the student's own generated state: the ball and each view's own car."""
        probe, p_mean, p_std, fpl = self.readout
        from donk.world_model import state_stream
        from donk.data.physics_tensor import RIGID_BODY_DIM, STATE_DIM

        if fpl != self.swm.state_fpl:
            raise ValueError(f"probe reads {fpl} frames per latent, the model generates {self.swm.state_fpl}")
        b, t = frame.shape[:2]
        P = self.n_players
        views = rearrange(frame, "b t (p h) w c -> (b p) t h w c", p=P)
        pd = next(probe.parameters()).dtype
        read = probe(views.to(pd)).float().reshape(b, P, t * fpl, STATE_DIM)
        read = read * p_std.to(read.device) + p_mean.to(read.device)
        own = state_stream.from_entity_layout(s_frame.detach().float(), fpl).reshape(b, t * fpl, STATE_DIM)
        m_mean, m_std = self.swm.state_mean.float(), self.swm.state_std.float()
        own = own * m_std + m_mean
        rb = RIGID_BODY_DIM
        std_e = m_std.reshape(-1, rb)
        read_e = read.reshape(b, P, t * fpl, -1, rb)
        own_e = own.reshape(b, t * fpl, -1, rb)
        terms = []
        for p in range(P):
            terms.append(((read_e[:, p, :, 0] - own_e[:, :, 0]) / std_e[0]) ** 2)
            terms.append(((read_e[:, p, :, 1] - own_e[:, :, 1 + p]) / std_e[1 + p]) ** 2)
        return torch.stack(terms).mean()


    @staticmethod
    def _encode_with(raw, swm, actions) -> Tensor:
        a = swm.action_encoder(actions)
        combine = getattr(raw, "_combine_player_actions", None)
        return combine(a) if combine is not None else a

    def encode_teacher_actions(self, actions) -> Tensor:
        """Actions encoded by the frozen teacher's action encoder."""
        with torch.no_grad():
            return self._encode_with(self.raw_teacher, self.twm, actions)

    def encode_fake_actions(self, actions, grad: bool = False) -> Tensor:
        """Actions encoded by the fake-score model's action encoder."""
        with nullcontext() if grad else torch.no_grad():
            return self._encode_with(self.raw_discriminator, self.dwm, actions)

    def encode_actions(self, actions) -> Tensor:
        """``ActionTensors`` -> ``(b, T, dim)`` conditioning, adding the multiplayer combination."""
        return self._encode_with(self.raw_student, self.swm, actions)

    @staticmethod
    def _extend_actions(a: Tensor, length: int) -> Tensor:
        """Encoded actions ``(b, T, d)`` continued to ``length`` positions (see ``rollout_context``):"""
        T = a.shape[1]
        if T >= length:
            return a
        if T < 3:
            raise ValueError("extending an action track needs at least 3 positions")
        idx, i, step = list(range(T)), T - 1, -1
        while len(idx) < length:
            if not 1 <= i + step <= T - 1:
                step = -step
            i += step
            idx.append(i)
        return a[:, torch.tensor(idx, device=a.device)]

    def _rollout_depth(self, train_step: int, device) -> int:
        """Rollout depth for this step, IDENTICAL on every rank."""
        cfg = self.config
        lo = cfg.rollout_frames_min
        if lo is None or lo >= cfg.rollout_frames:
            return cfg.rollout_frames
        gen = torch.Generator().manual_seed(train_step)
        return int(torch.randint(lo, cfg.rollout_frames + 1, (1,), generator=gen).item())

    def _cotrain_window(self, z: Tensor, a: Tensor, state: Tensor | None = None) -> tuple:
        """Slice a random contiguous sub-window for the anchor loss (offset is per-rank on purpose)."""
        window = self.config.cotrain_window
        if not window or window >= z.shape[1]:
            return z, a, state
        start = int(torch.randint(0, z.shape[1] - window + 1, (1,)).item())
        sl = slice(start, start + window)
        return z[:, sl], a[:, sl], (None if state is None else state[:, sl])

    def generator_step(self, z: Tensor, actions, train_step: int,
                       state: Tensor | None = None) -> tuple[dict[str, Tensor], Tensor]:
        """One generator update. Backward is done internally; gradients are left accumulated."""
        cfg = self.config
        losses: dict[str, Tensor] = {}
        if self.use_state and state is None:
            raise ValueError("the student carries the state stream: generator_step needs the state window")
        if not self.use_state and state is not None:
            raise ValueError("state was passed but the student has no state stream")

        self.raw_student.eval()
        self.raw_discriminator.eval()
        self.swm.world_model.train()

        generated: list[Tensor] = []
        generated_s: list[Tensor] = []
        with self._autocast(cache_enabled=False), _no_sync(self.student):
            a = self.encode_actions(actions)
            T = z.shape[1]
            if cfg.rollout_context is None:
                n_rollout = max(1, min(self._rollout_depth(train_step, z.device), T - 2))
                C = T - n_rollout
            else:
                C = min(cfg.rollout_context, T - 1)
                n_rollout = max(1, self._rollout_depth(train_step, z.device))
            end = C + n_rollout
            with torch.no_grad():
                kv = self.swm.encode_kv_cache(z[:, :C], a[:, :C], state[:, :C] if self.use_state else None)
            clean_past = z[:, C - 1 : C] if self.swm.config.use_clean_past else None
            window = z[:, :C].detach()
            s_window = state[:, :C].detach() if self.use_state else None
            clean_past_s = state[:, C - 1 : C] if (self.use_state and self.swm.config.use_clean_past) else None
            readout_on = cfg.readout_weight > 0 and train_step >= cfg.readout_start_step
            traj_sum = torch.zeros((), device=z.device)
            readout_sum = torch.zeros((), device=z.device)
            dmd_s_sum = torch.zeros((), device=z.device)

            a_src = self._extend_actions(a, end)
            a_roll = a_src.detach().requires_grad_(True)

            dmd_sum = torch.zeros((), device=z.device)
            bounds = self._segment_bounds(train_step, z.device)
            ext = lambda x: None if x is None else self._extend_actions(x, end)
            a_teacher = ext(self.encode_teacher_actions(actions))
            a_fake = ext(self.encode_fake_actions(actions)) if cfg.fake_score_from_teacher else None

            for frame_i in range(n_rollout):
                in_graph = frame_i >= n_rollout - cfg.grad_frames
                pos = C + frame_i
                a_here = a_roll[:, pos : pos + 1]

                L = min(cfg.score_window or C, C)
                w_sc = window[:, C - L :]
                sw_sc = None if s_window is None else s_window[:, C - L :]
                a_score = (a_roll if a_fake is None else a_fake)[:, pos - L + 1 : pos + 1]
                a_real = a_teacher[:, pos - L + 1 : pos + 1]
                noise = torch.randn_like(z[:, -1:])
                s_noise = torch.randn_like(state[:, -1:]) if self.use_state else None
                with nullcontext() if in_graph else torch.no_grad():
                    frame, s_frame = self._shortcut_denoise(
                        noise, a_here, kv, clean_past, in_graph, s_noise, clean_past_s, bounds
                    )

                if in_graph:
                    total = torch.zeros((), device=z.device)
                    loss = torch.zeros((), device=z.device)
                    if cfg.dmd_loss_weight > 0:
                        grad, grad_s = self._dmd_gradient(frame, w_sc, a_score, s_frame, sw_sc, a_real=a_real)
                        loss = torch.nn.functional.mse_loss(frame, (frame - grad).detach())
                        total = cfg.dmd_loss_weight * loss
                        if self.use_state and cfg.dmd_state_weight > 0:
                            l_s = torch.nn.functional.mse_loss(s_frame, (s_frame - grad_s).detach())
                            total = total + cfg.dmd_state_weight * l_s
                            dmd_s_sum = dmd_s_sum + l_s.detach()
                    if self.use_state:
                        if cfg.traj_align_weight > 0:
                            _, s_star = self._teacher_endpoint(noise, s_noise, window, s_window,
                                                               a_teacher[:, pos - C + 1 : pos + 1])
                            l_t = torch.nn.functional.mse_loss(s_frame.float(), s_star)
                            total = total + cfg.traj_align_weight * l_t
                            traj_sum = traj_sum + l_t.detach()
                        if readout_on:
                            l_r = self._readout_loss(frame, s_frame)
                            total = total + cfg.readout_weight * l_r
                            readout_sum = readout_sum + l_r.detach()

                    if total.requires_grad:
                        (total / cfg.grad_frames).backward()
                    dmd_sum = dmd_sum + loss.detach()
                    generated.append(frame.detach())
                    if s_frame is not None:
                        generated_s.append(s_frame.detach())

                frame = frame.detach()
                if frame_i < n_rollout - 1:
                    with torch.no_grad():
                        self.swm.advance_kv_cache(
                            kv, frame, a_here, clean_past=clean_past, noise_level=cfg.cache_noise_level,
                            state_frame=None if s_frame is None else s_frame.detach(),
                            clean_past_state=clean_past_s,
                        )
                clean_past = frame if self.swm.config.use_clean_past else None
                window = torch.cat([window[:, 1:], frame], dim=1)
                if self.use_state:
                    s_frame = s_frame.detach()
                    clean_past_s = s_frame if self.swm.config.use_clean_past else None
                    s_window = torch.cat([s_window[:, 1:], s_frame], dim=1)

            self._disc_window = (window.detach(), None if s_window is None else s_window.detach(),
                                 end - C, end, n_rollout)
            losses["loss_dmd"] = dmd_sum / max(1, cfg.grad_frames)
            losses["rollout_depth"] = torch.tensor(float(n_rollout), device=z.device)
            if bounds is not None:
                losses["rollout_jump"] = (bounds[0][bounds[1] + 1] - bounds[0][bounds[1]]).float()
            if self.use_state:
                j = max(1, cfg.grad_frames)
                losses["loss_dmd_state"] = dmd_s_sum / j
                losses["loss_traj_align"] = traj_sum / j
                losses["loss_readout"] = readout_sum / j

        if a_roll.grad is not None:
            with _no_sync(self.student):
                a_src.backward(a_roll.grad)

        del kv, window

        if cfg.cotrain_forward_kl:
            self.raw_student.train()
            with self._autocast():
                z_co, a_co, s_co = self._cotrain_window(z, self.encode_actions(actions), state)
                s1 = self.swm.diffusion_loss(z_co, a_co, train_step=train_step, state=s_co)
            (cfg.cotrain_loss_weight * s1["loss_total"]).backward()
            losses.update({f"cotrain_{k}": v.detach() for k, v in s1.items()})
        elif a_roll.grad is None:
            logger.warning("opd step produced no gradient: no in-graph frame and no cotrain loss.")

        losses["loss_total"] = sum(
            v for k, v in losses.items() if k in ("loss_dmd", "cotrain_loss_total")
        )
        self.last_generated_state = (
            torch.cat(generated_s, dim=1) if generated_s else (state[:, -1:].detach() if self.use_state else None)
        )
        return losses, torch.cat(generated, dim=1) if generated else z[:, -1:].detach()

    def discriminator_step(self, z_gen: Tensor, z_ctx: Tensor, actions, train_step: int,
                           s_gen: Tensor | None = None, s_ctx: Tensor | None = None) -> dict[str, Tensor]:
        """Train the fake score on the student's own samples with the plain forward loss."""
        self.raw_discriminator.train()
        if getattr(self, "_disc_window", None) is None:
            raise ValueError("discriminator_step needs a DMD generator_step first (it trains on that rollout)")
        window, s_win, lo, hi, n_gen = self._disc_window


        if self.config.fake_score_from_teacher:
            a = self.encode_fake_actions(actions, grad=True)
        else:
            a = self.encode_actions(actions).detach()
        a = self._extend_actions(a, hi)[:, lo:hi]
        if self.use_state and s_win is None:
            raise ValueError("dual stream: the recorded rollout has no state window")
        keep = self.config.cotrain_window
        if keep and keep < window.shape[1]:
            window, a = window[:, -keep:], a[:, -keep:]
            s_win = None if s_win is None else s_win[:, -keep:]
        kw = {}
        if self.config.fake_score_generated_only:


            kw["clean_prefix"] = window.shape[1] - 1
        with self._autocast():
            out = self.dwm.diffusion_loss(window, a, train_step=train_step, state=s_win, **kw)
        out["loss_total"].backward()
        return {f"disc_{k}": v.detach() for k, v in out.items()}
