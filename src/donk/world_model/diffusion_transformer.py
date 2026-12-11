"""The diffusion transformer: the action-conditioned flow-matching network over codec latents."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint
from einops import rearrange, repeat
from torch import Tensor

from donk.ml.attention import SelfAttentionConfig
from donk.ml.init import init_weights
from donk.world_model.config import LatentWorldModelConfig
from donk.world_model.layers.rope import RoPE, SpatialRoPE2D
from donk.world_model.layers.timestep_encoder import DiffusionTimeEmbedding
from donk.world_model.layers.transformer import AdaSTBlock


class DiffusionTransformer(nn.Module):
    """Action-conditioned flow-matching transformer over the codec latent grid."""

    def __init__(
        self,
        config: LatentWorldModelConfig,
        latent_dim: int,
        temporal_downsampling: int,
        spatial_downsampling: int,
        n_latent_frames: int | None = None,
        state_entity_dims: list[int] | None = None,
    ):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size

        self.n_latent_frames = n_latent_frames or config.video.timesteps // temporal_downsampling
        self.latent_height, self.latent_width = (
            (config.video.height // (spatial_downsampling * self.patch_size)),
            (config.video.width // (spatial_downsampling * self.patch_size)),
        )
        hidden_dim = config.hidden_dim

        self.register_tokens = None
        self.n_register_tokens = config.n_register_tokens
        if self.n_register_tokens > 0:
            self.register_tokens = nn.Parameter(
                0.02 * torch.randn(1, self.n_register_tokens, 1, 1, hidden_dim)
            )


        self.spatial_register_token = None
        if config.spatial_register:
            self.spatial_register_token = nn.Parameter(0.02 * torch.randn(hidden_dim))
        self.n_views = max(1, int(getattr(config, "cross_view_n_views", 1)))

        self.latent_tokens_proj = nn.Linear(latent_dim * self.patch_size**2, hidden_dim)


        self.past_proj = None
        if config.use_clean_past:
            self.past_proj = nn.Linear(latent_dim * self.patch_size**2, hidden_dim)

        head_dim = hidden_dim // config.n_head


        self.spatial_rope = SpatialRoPE2D(dim=head_dim)


        self.rope = RoPE(dim=head_dim)

        self.diffusion_time_embedding = DiffusionTimeEmbedding(dim=hidden_dim)


        self.diffusion_time_embedding_delta = None
        if config.two_time_conditioning:
            self.diffusion_time_embedding_delta = DiffusionTimeEmbedding(dim=hidden_dim)

        def has_time_attention(i: int, n_layers: int):
            return (i % config.time_attention_every == 0) or (i == (n_layers - 1))

        self.transformer = nn.ModuleList(
            [
                AdaSTBlock(
                    SelfAttentionConfig(
                        embed_dim=hidden_dim,
                        num_heads=config.n_head,
                        num_kv_heads=config.n_kv_head,
                        gating=config.attention_gating,
                    ),
                    cond_dim=hidden_dim,
                    causal=config.causal,
                    time_attention=has_time_attention(i, config.n_layers),
                    ada_attn_ln=config.ada_attn_ln,
                )
                for i in range(config.n_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, latent_dim * self.patch_size**2)


        self.state_entity_dims = (
            list(state_entity_dims) if (config.state_stream_enabled and state_entity_dims) else None
        )
        self.state_encoders = None
        self.state_past_encoders = None
        self.state_decoders = None
        self.state_entity_embed = None
        self.state_row_filler = None
        if self.state_entity_dims is not None:
            n_entities = len(self.state_entity_dims)
            if n_entities > self.latent_width:
                raise ValueError(
                    f"{n_entities} state entities do not fit in a grid row of width {self.latent_width}"
                )
            widths = sorted(set(self.state_entity_dims))
            self.state_encoders = nn.ModuleDict({str(d): nn.Linear(d, hidden_dim) for d in widths})
            if config.use_clean_past:
                self.state_past_encoders = nn.ModuleDict({str(d): nn.Linear(d, hidden_dim) for d in widths})
            self.state_decoders = nn.ModuleDict({str(d): nn.Linear(hidden_dim, d) for d in widths})
            self.state_entity_embed = nn.Parameter(0.02 * torch.randn(n_entities, hidden_dim))
            if n_entities < self.latent_width:
                self.state_row_filler = nn.Parameter(
                    0.02 * torch.randn(self.latent_width - n_entities, hidden_dim)
                )


        self.state_entity_views = None
        sev = getattr(config, "state_entity_views", None)
        if sev is not None:
            if self.state_entity_dims is None:
                raise ValueError("state_entity_views needs the state stream's entities")
            n_ent = len(self.state_entity_dims)
            if len(sev) != n_ent:
                raise ValueError(f"state_entity_views has {len(sev)} entries for {n_ent} state entities")
            if self.n_views <= 1:
                raise ValueError("state_entity_views needs tiled views (cross_view_n_views > 1, set by the wrapper)")
            if any(int(v) < -1 or int(v) >= self.n_views for v in sev):
                raise ValueError(f"state_entity_views {list(sev)}: entries must be -1 or a view in 0..{self.n_views - 1}")
            idx = [int(v) if int(v) >= 0 else self.n_views for v in sev] + [self.n_views] * (self.latent_width - n_ent)
            self.register_buffer("_state_row_action_index", torch.tensor(idx, dtype=torch.long), persistent=False)
            self.state_entity_views = [int(v) for v in sev]

        self.apply(init_weights)

    def _state_row(self, state_t: Tensor, clean_past_state: Tensor | None) -> Tensor:
        """Entity-grouped state ``(b, t, sum(dims))`` -> one grid row of tokens ``(b, t, 1, w, c)``."""
        assert self.state_entity_dims is not None and self.state_encoders is not None
        b, t, _ = state_t.shape
        chunks = torch.split(state_t, self.state_entity_dims, dim=-1)
        past = None
        if clean_past_state is not None:
            assert self.state_past_encoders is not None, (
                "clean_past_state was passed but past-conditioning is disabled (config.use_clean_past=False)."
            )
            past = torch.split(clean_past_state, self.state_entity_dims, dim=-1)
        tokens = []
        for e, (width, x) in enumerate(zip(self.state_entity_dims, chunks)):
            tok = self.state_encoders[str(width)](x)
            if past is not None:
                tok = tok + self.state_past_encoders[str(width)](past[e])
            tokens.append(tok + self.state_entity_embed[e])
        row = torch.stack(tokens, dim=2)
        if self.state_row_filler is not None:
            row = torch.cat([row, self.state_row_filler.to(row.dtype).expand(b, t, -1, -1)], dim=2)
        return row.unsqueeze(2)

    def _read_state_row(self, row: Tensor) -> Tensor:
        """The state row's tokens ``(b, t, w, c)`` -> entity-grouped state velocity ``(b, t, sum(dims))``."""
        assert self.state_entity_dims is not None and self.state_decoders is not None
        return torch.cat(
            [self.state_decoders[str(width)](row[:, :, e]) for e, width in enumerate(self.state_entity_dims)],
            dim=-1,
        )

    def forward(
        self,
        z_t: Tensor,
        a: Tensor,
        tau: Tensor,
        tau_delta: Tensor | None = None,
        return_kv: bool = False,

        kv_caches=None,

        clean_past: Tensor | None = None,

        activation_checkpointing: bool | None = None,


        state_t: Tensor | None = None,
        clean_past_state: Tensor | None = None,
        return_state: bool = False,
    ) -> Tensor | tuple:
        if activation_checkpointing is None:
            activation_checkpointing = self.config.activation_checkpointing is True

        if self.patch_size > 1:
            z_t = rearrange(
                z_t,
                "b t (h p_h) (w p_w) c -> b t h w (p_h p_w c)",
                p_h=self.patch_size,
                p_w=self.patch_size,
            )
            if clean_past is not None:
                clean_past = rearrange(
                    clean_past,
                    "b t (h p_h) (w p_w) c -> b t h w (p_h p_w c)",
                    p_h=self.patch_size,
                    p_w=self.patch_size,
                )
        b, t, h, w, _ = z_t.shape
        h_content = h

        z_t = self.latent_tokens_proj(z_t)
        if clean_past is not None:
            assert self.past_proj is not None, (
                "clean_past was passed but past-conditioning is disabled (config.use_clean_past=False)."
            )
            z_t = z_t + self.past_proj(clean_past)

        if self.spatial_register_token is not None:
            spatial_register = repeat(self.spatial_register_token, "c -> b t 1 w c", b=b, t=t, w=w)
            z_t = torch.cat([z_t, spatial_register], dim=2)
            h = z_t.shape[2]

        a_shared_row = None
        if a.dim() == 4:


            n_views = self.n_views if self.n_views > 1 else a.shape[2]
            if a.shape[2] == n_views + 1:
                a_views, a_shared = a[:, :, :n_views], a[:, :, n_views]
            elif a.shape[2] == n_views:
                a_views, a_shared = a, a.mean(dim=2)
            else:
                raise ValueError(f"{a.shape[2]} per-view action streams for {self.n_views} tiled views "
                                 f"(expected {n_views}, or {n_views + 1} with a shared stream)")
            if h_content % n_views:
                raise ValueError(f"{n_views} per-view action streams for {h_content} content rows")
            a = torch.cat([a_views.repeat_interleave(h_content // n_views, dim=2),
                           a_shared[:, :, None].expand(-1, -1, h - h_content, -1)], dim=2)
            a = a[:, :, :, None, :].expand(-1, -1, -1, w, -1)
            if self.state_entity_views is not None:
                a_all = torch.cat([a_views, a_shared[:, :, None]], dim=2)
                a_shared_row = a_all[:, :, self._state_row_action_index][:, :, None]
            else:
                a_shared_row = a_shared[:, :, None, None, :].expand(-1, -1, 1, w, -1)
        else:
            if self.state_entity_views is not None:
                raise ValueError("state_entity_views is set but the actions are one fused stream: per-car actions need "
                                 "per-view actions (the wrapper's player_action_mode 'local')")
            a = rearrange(a, "b t c -> b t 1 1 c").repeat(1, 1, h, w, 1)

        tau_emb = self.diffusion_time_embedding(tau)
        if self.diffusion_time_embedding_delta is not None:
            if tau_delta is None:
                tau_delta = torch.zeros_like(tau)
            tau_emb = tau_emb + self.diffusion_time_embedding_delta(tau_delta)
        tau_emb = tau_emb.repeat(1, 1, h, w, 1)

        sequence = z_t
        cond = a + tau_emb


        if (self.state_entity_dims is not None or self.spatial_register_token is not None) and w != self.latent_width:


            raise ValueError(
                f"grid width {w} differs from the width the appended rows were built for "
                f"({self.latent_width}); state and register rows require the training resolution"
            )
        if self.state_entity_dims is not None:
            if state_t is None:
                raise ValueError(
                    "the state stream is enabled, so every forward needs state_t (the noised state); "
                    "running without it would silently change the grid the model was trained on"
                )
            sequence = torch.cat([sequence, self._state_row(state_t, clean_past_state).to(sequence.dtype)], dim=2)


            cond = torch.cat([cond, cond[:, :, :1] if a_shared_row is None else a_shared_row + tau_emb[:, :, :1]], dim=2)
        elif state_t is not None:
            raise AssertionError("state_t was passed but the state stream is disabled (config.state_stream_enabled).")
        grid_h = sequence.shape[2]

        if (self.register_tokens is not None) and (kv_caches is None):
            register_tokens = self.register_tokens.repeat(b, 1, grid_h, w, 1)
            sequence = torch.cat([register_tokens, sequence], dim=1)

            cond_register_tokens = torch.zeros_like(register_tokens)
            cond = torch.cat([cond_register_tokens, cond], dim=1)

        rope_len = sequence.shape[1]
        if kv_caches is not None:
            rope_len += next(kv for kv in kv_caches if kv is not None)[0].shape[1]
        temporal_rotary_emb = self.rope(rope_len, sequence.device)

        spatial_rotary_emb = self.spatial_rope(grid_h, w, sequence.device)

        new_kv_caches = []
        for i, layer in enumerate(self.transformer):
            kv_cache_i = kv_caches[i] if kv_caches is not None else None
            if self.training and activation_checkpointing and return_kv:
                sequence, to_cache = torch.utils.checkpoint.checkpoint(  # type: ignore[misc]
                    layer, sequence, cond, temporal_rotary_emb, spatial_rotary_emb,
                    return_kv=True, kv_cache=kv_cache_i, use_reentrant=False,
                )
                new_kv_caches.append(to_cache)
                continue
            if self.training and activation_checkpointing:
                sequence, _ = torch.utils.checkpoint.checkpoint(  # type: ignore[misc]
                    layer,
                    sequence,
                    cond,
                    temporal_rotary_emb,
                    spatial_rotary_emb,
                    kv_cache=kv_cache_i,
                    use_reentrant=False,
                )
            else:
                sequence, to_cache = layer(
                    sequence,
                    cond,
                    temporal_rotary_emb=temporal_rotary_emb,
                    spatial_rotary_emb=spatial_rotary_emb,
                    return_kv=return_kv,
                    kv_cache=kv_cache_i,
                )
                if return_kv:
                    new_kv_caches.append(to_cache)

        if (self.register_tokens is not None) and (kv_caches is None):
            sequence = sequence[:, self.n_register_tokens :]

        pred_state = None
        if return_state:
            if self.state_entity_dims is None:
                raise AssertionError("return_state=True but the state stream is disabled (config.state_stream_enabled).")
            pred_state = self._read_state_row(sequence[:, :, -1])

        sequence = sequence[:, :, :h_content]

        pred_v = self.head(sequence)

        if self.patch_size > 1:
            pred_v = rearrange(
                pred_v,
                "b t h w (p_h p_w c) -> b t (h p_h) (w p_w) c",
                p_h=self.patch_size,
                p_w=self.patch_size,
            )


        if return_kv and return_state:
            return pred_v, new_kv_caches, pred_state
        if return_kv:
            return pred_v, new_kv_caches
        if return_state:
            return pred_v, pred_state
        return pred_v
