"""ASLFlowPoseGenerator: Fast ~22M Rectified-Flow DiT-1D Pose Generator in FSQ Continuous Latent Space.

Model 2 in the 2-stage neural ASL architecture:
  Model 1 (Halo-post-trained Ministral-3-3B or Qwen3-4B):
      English -> compact `<gloss> ... </gloss> <nmm> ... </nmm>` (~35 tokens, ~0.15s)
  Model 2 (ASLFlowPoseGenerator + frozen FSQ-v8 decoder):
      ASL lingo -> continuous 5 Hz FSQ latents [T', D_lat] via 16-step Heun ODE (~25 ms GPU)
                -> crisp 15 FPS canonical 123-pt WholeBody poses [T, 123, 2] (~3 ms)

Key properties:
  - 100% continuous neural motion trained on real human fluent + isolated signing (ZERO dictionary stitching).
  - Operates in FSQ-v8's compact bounded [-1, 1] 6-part continuous latent space (19 dims/step):
    guarantees wrist-anchored hands (`gap == 0.0000`), sharp handshapes, and smooth 15 FPS kinematics.
  - Built-in Duration Predictor + NMM conditioning + Classifier-Free Guidance (CFG).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asl_puppet.tokenizer.fsq_tokenizer import (
    PART_NAMES,
    FactoredASLTokenizer,
    merge_canonical_parts,
    split_canonical_parts,
)


def parse_nmm_vec(nmm_tag: str) -> list[float]:
    t = (nmm_tag or "").lower()
    return [
        1.0 if "neg" in t else 0.0,
        1.0 if "yn-q" in t else 0.0,
        1.0 if "wh-q" in t else 0.0,
        1.0 if "topic" in t else 0.0,
    ]


def format_flow_condition_text(
    *,
    gloss: str = "",
    nmm: str = "neutral",
    english: str = "",
    is_isolated: bool = False,
) -> str:
    """Canonical conditioning string consumed by the frozen text encoder (v1 backward-compatible)."""
    g = " ".join((gloss or "").strip().upper().split())
    e = " ".join((english or "").strip().split())
    nm = (nmm or "neutral").strip().lower() or "neutral"
    if is_isolated:
        return f"isolated sign: {g or e.upper()}"
    if g:
        return f"asl gloss: {g} | nmm: {nm}"
    return f"english: {e} | nmm: {nm}"


def format_flow_gloss_only(gloss: str) -> str:
    """Pure lowercase ASL gloss text for v2 BGE-small conditioning (no prefix dilution!).

    NMM flags and isolated/fluent mode are conditioned cleanly through `meta_vec`,
    allowing fluent multi-sign glosses and isolated signs to share identical BGE token embeddings.
    """
    return " ".join((gloss or "").strip().lower().split())


def audit_pose_anatomy(preds: list[np.ndarray], reals: list[np.ndarray]) -> dict[str, float]:
    """Comprehensive motion realism & anatomical proportion audit (shoulders = 1.0 unit)."""
    pl: list[int] = []
    rl: list[int] = []
    pv: list[float] = []
    rv: list[float] = []
    gaps: list[float] = []
    fsegs: list[float] = []
    palms: list[float] = []
    forearms: list[float] = []
    for p, r in zip(preds, reals, strict=True):
        pl.append(len(p))
        rl.append(len(r))
        if len(p) >= 2:
            pv.append(
                float(
                    np.maximum(
                        np.linalg.norm(np.diff(p[:, 10], axis=0), axis=-1),
                        np.linalg.norm(np.diff(p[:, 9], axis=0), axis=-1),
                    ).mean()
                )
            )
        if len(r) >= 2:
            rv.append(
                float(
                    np.maximum(
                        np.linalg.norm(np.diff(r[:, 10], axis=0), axis=-1),
                        np.linalg.norm(np.diff(r[:, 9], axis=0), axis=-1),
                    ).mean()
                )
            )
        gap_l = np.linalg.norm(p[:, 13] - p[:, 9], axis=-1)
        gap_r = np.linalg.norm(p[:, 34] - p[:, 10], axis=-1)
        gaps.append(float(max(gap_l.max(), gap_r.max())))

        fa_l = np.linalg.norm(p[:, 9] - p[:, 7], axis=-1)
        fa_r = np.linalg.norm(p[:, 10] - p[:, 8], axis=-1)
        forearms.extend(fa_l.tolist())
        forearms.extend(fa_r.tolist())

        for h0 in (13, 34):
            hand = p[:, h0 : h0 + 21]
            # Middle MCP (9) distance from hand wrist (0) = palm scale
            palm = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1)
            palms.extend(palm.tolist())
            for b in (1, 5, 9, 13, 17):
                for k in range(3):
                    seg = np.linalg.norm(hand[:, b + k + 1] - hand[:, b + k], axis=-1)
                    fsegs.append(float(seg.max()))

    return {
        "pred_len": round(float(np.mean(pl)), 1) if pl else 0.0,
        "real_len": round(float(np.mean(rl)), 1) if rl else 0.0,
        "len_ratio": round(float(np.mean(pl) / max(np.mean(rl), 1e-4)), 3) if pl else 0.0,
        "pred_vel": round(float(np.mean(pv)), 4) if pv else 0.0,
        "real_vel": round(float(np.mean(rv)), 4) if rv else 0.0,
        "vel_ratio": round(float(np.mean(pv) / max(np.mean(rv), 1e-4)), 3) if pv and rv else 0.0,
        "max_wrist_gap": round(float(np.max(gaps)), 5) if gaps else 0.0,
        "max_finger_seg": round(float(np.max(fsegs)), 4) if fsegs else 0.0,
        "p99_palm": round(float(np.percentile(palms, 99)), 4) if palms else 0.0,
        "max_palm": round(float(np.max(palms)), 4) if palms else 0.0,
        "p99_forearm": round(float(np.percentile(forearms, 99)), 4) if forearms else 0.0,
        "max_forearm": round(float(np.max(forearms)), 4) if forearms else 0.0,
    }


@torch.no_grad()
def encode_clips_to_fsq_latents(
    fsq: FactoredASLTokenizer,
    clips_xy: list[np.ndarray],
    *,
    device: torch.device,
    batch_size: int = 128,
) -> list[np.ndarray]:
    """Encode variable-length canonical [T, 123, 2] clips into continuous bounded FSQ latents [T', D_lat] float16."""
    fsq.eval()
    stride = int(fsq.config.stride)
    out: list[np.ndarray | None] = [None] * len(clips_xy)
    order = sorted(range(len(clips_xy)), key=lambda i: len(clips_xy[i]))

    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        lens = [len(clips_xy[i]) for i in idxs]
        max_t = max(lens)
        rem = max_t % stride
        pad_t = max_t if rem == 0 else max_t + (stride - rem)

        buf = np.zeros((len(idxs), pad_t, 123, 2), dtype=np.float32)
        for bi, ci in enumerate(idxs):
            xy = clips_xy[ci]
            L = len(xy)
            buf[bi, :L] = xy
            if L < pad_t:
                buf[bi, L:] = xy[-1:]

        x_t = torch.from_numpy(buf).to(device)
        parts = split_canonical_parts(x_t)
        part_latents: list[torch.Tensor] = []
        for name in PART_NAMES:
            p_mod = fsq.parts[name]
            x_norm = (parts[name] - p_mod.in_mean) / p_mod.in_std
            h = p_mod.encoder(x_norm.transpose(1, 2)).transpose(1, 2)
            # Continuous bounded latent in [-1, 1] (no quantization rounding noise!)
            bounded = p_mod.fsq._bound(h)
            half_width = p_mod.fsq._levels // 2
            z_cont = bounded / half_width
            part_latents.append(z_cont)
        z_cat = torch.cat(part_latents, dim=-1).cpu().numpy()  # [B, T'_pad, D_lat]

        for bi, ci in enumerate(idxs):
            n_steps = max(1, (lens[bi] + stride - 1) // stride)
            out[ci] = z_cat[bi, :n_steps].astype(np.float16)

    return [x for x in out if x is not None]


@torch.no_grad()
def decode_fsq_latents_to_xy(
    fsq: FactoredASLTokenizer,
    z_lat: torch.Tensor,
    *,
    target_len: int | None = None,
) -> torch.Tensor:
    """Decode continuous FSQ latent tensor [B, T', D_lat] -> canonical poses [B, T, 123, 2]."""
    fsq.eval()
    decoded: dict[str, torch.Tensor] = {}
    offset = 0
    for name in PART_NAMES:
        d = len(fsq.config.levels_for(name))
        z_part = z_lat[..., offset : offset + d].clamp(-0.98, 0.98)
        offset += d
        decoded[name] = fsq.parts[name].decode_codes(z_part, target_len=target_len)
    return merge_canonical_parts(decoded)


@dataclass
class FlowGeneratorConfig:
    latent_dim: int = 19
    part_dims: tuple[int, ...] = (3, 3, 3, 3, 3, 4)
    text_dim: int = 384
    text_encoder_name: str = "BAAI/bge-small-en-v1.5"
    d_model: int = 384
    nhead: int = 6
    num_layers: int = 8
    ff_mult: int = 4
    dropout: float = 0.10
    max_steps: int = 120
    stride: int = 3

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["part_dims"] = list(self.part_dims)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FlowGeneratorConfig":
        kw = dict(d)
        if "part_dims" in kw:
            kw["part_dims"] = tuple(int(x) for x in kw["part_dims"])
        return cls(**kw)


def _sinusoidal_embedding(pos: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for 1D positions or flow timesteps [...,] -> [..., dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=pos.device, dtype=torch.float32) / max(half - 1, 1))
    args = pos.float().unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _AdaLNZeroDiTBlock(nn.Module):
    """1D DiT block with AdaLN-Zero timestep/global conditioning + token-level text cross-attention."""

    def __init__(self, d_model: int, nhead: int, ff_mult: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )
        # 6 AdaLN-Zero params: shift1, scale1, gate1, shift3, scale3, gate3
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        ctx_seq: torch.Tensor,
        *,
        x_pad_mask: torch.Tensor | None = None,
        ctx_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift3, scale3, gate3 = self.ada_mlp(cond_vec).chunk(6, dim=-1)

        # 1. Temporal self-attention
        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        sa, _ = self.self_attn(h, h, h, key_padding_mask=x_pad_mask, need_weights=False)
        x = x + gate1.unsqueeze(1) * sa

        # 2. Cross-attention to ASL gloss/NMM token sequence
        h2 = self.norm2(x)
        ca, _ = self.cross_attn(h2, ctx_seq, ctx_seq, key_padding_mask=ctx_pad_mask, need_weights=False)
        x = x + ca

        # 3. Feed-forward
        h3 = self.norm3(x) * (1.0 + scale3.unsqueeze(1)) + shift3.unsqueeze(1)
        x = x + gate3.unsqueeze(1) * self.ffn(h3)
        return x


class ASLFlowPoseGenerator(nn.Module):
    """~22M-parameter Rectified-Flow DiT-1D mapping ASL lingo -> continuous 5 Hz FSQ latents."""

    def __init__(self, cfg: FlowGeneratorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.in_proj = nn.Linear(cfg.latent_dim, d)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.text_seq_proj = nn.Sequential(nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, d))
        self.text_glob_proj = nn.Sequential(nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.meta_proj = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))  # [neg, yn-q, wh-q, topic, is_iso]

        # Learned unconditional token for Classifier-Free Guidance (CFG)
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, d))
        self.null_glob = nn.Parameter(torch.zeros(1, d))

        # Built-in duration predictor: predicts log(num_5hz_steps) from text_glob + meta + word_count_log
        self.dur_head = nn.Sequential(
            nn.Linear(cfg.text_dim + 6, 256),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self.blocks = nn.ModuleList(
            [_AdaLNZeroDiTBlock(d, cfg.nhead, ff_mult=cfg.ff_mult, dropout=cfg.dropout) for _ in range(cfg.num_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_proj = nn.Linear(d, cfg.latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Register per-latent-channel loss weights (emphasize arms + hands + face over torso!)
        part_w_map = {"torso": 0.7, "larm": 2.2, "rarm": 2.2, "lhand": 2.2, "rhand": 2.2, "face": 1.5}
        ch_w: list[float] = []
        for name, dim in zip(PART_NAMES, cfg.part_dims, strict=True):
            ch_w.extend([part_w_map[name]] * dim)
        self.register_buffer("channel_weights", torch.tensor(ch_w, dtype=torch.float32), persistent=False)

    def predict_steps(
        self,
        text_glob: torch.Tensor,
        meta_vec: torch.Tensor,
        word_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Predict log(num_5hz_steps) [B] from pooled text embedding, meta [B,5], and word_counts [B]."""
        wc_feat = torch.log1p(word_counts.float().clamp_min(0.0)).unsqueeze(-1)
        feat = torch.cat([text_glob, meta_vec, wc_feat], dim=-1)
        return self.dur_head(feat).squeeze(-1)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        text_seq: torch.Tensor,
        text_mask: torch.Tensor,
        text_glob: torch.Tensor,
        meta_vec: torch.Tensor,
        *,
        z_mask: torch.Tensor | None = None,
        uncond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict flow velocity v_theta(z_t, t, cond) of shape [B, T', latent_dim].

        `text_mask`: True where text token is VALID (`[B, L]`).
        `z_mask`:    True where motion beat is VALID (`[B, T']`).
        `uncond_mask`: True for batch items dropped to unconditional for CFG (`[B]`).
        """
        bsz, t_len, _ = z_t.shape
        device = z_t.device

        pos = torch.arange(t_len, device=device)
        pos_emb = _sinusoidal_embedding(pos, self.cfg.d_model).to(z_t.dtype)  # [T', D]
        x = self.in_proj(z_t) + pos_emb.unsqueeze(0)

        t_emb = self.time_mlp(_sinusoidal_embedding(t * 1000.0, self.cfg.d_model).to(z_t.dtype))  # [B, D]
        g_emb = self.text_glob_proj(text_glob) + self.meta_proj(meta_vec)  # [B, D]
        ctx = self.text_seq_proj(text_seq)  # [B, L, D]
        ctx_pad_mask = ~text_mask.bool()  # True = ignored by MultiheadAttention

        if uncond_mask is not None and uncond_mask.any():
            um = uncond_mask.bool()
            g_emb = torch.where(um.unsqueeze(-1), self.null_glob.to(g_emb.dtype).expand(bsz, -1), g_emb)
            null_seq = self.null_ctx.to(ctx.dtype).expand(bsz, ctx.shape[1], -1)
            ctx = torch.where(um[:, None, None], null_seq, ctx)
            # Ensure at least position 0 is unmasked for unconditional rows so attention never produces NaN
            safe_pad = ctx_pad_mask.clone()
            safe_pad[um, :] = True
            safe_pad[um, 0] = False
            ctx_pad_mask = safe_pad

        cond_vec = t_emb + g_emb
        x_pad_mask = (~z_mask.bool()) if z_mask is not None else None

        for blk in self.blocks:
            x = blk(x, cond_vec, ctx, x_pad_mask=x_pad_mask, ctx_pad_mask=ctx_pad_mask)

        shift_f, scale_f = self.final_ada(cond_vec).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)
        return self.out_proj(x)

    def compute_training_loss(
        self,
        z1: torch.Tensor,
        z_mask: torch.Tensor,
        text_seq: torch.Tensor,
        text_mask: torch.Tensor,
        text_glob: torch.Tensor,
        meta_vec: torch.Tensor,
        word_counts: torch.Tensor,
        *,
        cfg_drop_prob: float = 0.12,
        vel_weight: float = 0.30,
        dur_weight: float = 0.15,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Rectified Flow velocity MSE + implied temporal velocity smoothness + duration Smooth-L1."""
        bsz, t_len, _ = z1.shape
        device = z1.device

        # Logit-normal timestep sampling (SD3 / Flux): focuses capacity on mid-trajectory structure
        t = torch.sigmoid(torch.randn(bsz, device=device)).clamp(1e-4, 1.0 - 1e-4)
        eps = torch.randn_like(z1)
        t_view = t[:, None, None]
        z_t = (1.0 - t_view) * eps + t_view * z1
        v_target = z1 - eps

        uncond_mask = (torch.rand(bsz, device=device) < cfg_drop_prob) if cfg_drop_prob > 0 else None
        v_pred = self.forward(
            z_t, t, text_seq, text_mask, text_glob, meta_vec, z_mask=z_mask, uncond_mask=uncond_mask
        )

        # Weighted per-channel flow MSE masked to valid motion beats
        w_ch = self.channel_weights.to(v_pred.dtype).view(1, 1, -1)
        m = z_mask.float().unsqueeze(-1)  # [B, T', 1]
        sq_err = (v_pred - v_target).pow(2) * w_ch
        denom = (m * w_ch).sum().clamp_min(1.0)
        flow_loss = (sq_err * m).sum() / denom

        # Implied clean velocity smoothness loss (for t > 0.25 so early noisy steps aren't distorted)
        vel_loss = torch.zeros((), device=device, dtype=v_pred.dtype)
        if vel_weight > 0.0 and t_len >= 2:
            z1_hat = z_t + (1.0 - t_view) * v_pred
            dv_pred = z1_hat[:, 1:] - z1_hat[:, :-1]
            dv_true = z1[:, 1:] - z1[:, :-1]
            pair_m = (z_mask[:, 1:] & z_mask[:, :-1]).float().unsqueeze(-1) * (t > 0.25).float()[:, None, None]
            v_denom = (pair_m * w_ch).sum().clamp_min(1.0)
            vel_loss = ((dv_pred - dv_true).pow(2) * w_ch * pair_m).sum() / v_denom

        # Duration prediction loss (predict log(num_steps))
        true_steps = z_mask.float().sum(dim=1).clamp_min(1.0)
        pred_log_steps = self.predict_steps(text_glob, meta_vec, word_counts)
        dur_loss = F.smooth_l1_loss(pred_log_steps, torch.log(true_steps))

        total = flow_loss + vel_weight * vel_loss + dur_weight * dur_loss
        logs = {
            "total": float(total.detach().cpu()),
            "flow": float(flow_loss.detach().cpu()),
            "vel": float(vel_loss.detach().cpu()),
            "dur": float(dur_loss.detach().cpu()),
        }
        return total, logs

    @torch.no_grad()
    def sample_latents(
        self,
        text_seq: torch.Tensor,
        text_mask: torch.Tensor,
        text_glob: torch.Tensor,
        meta_vec: torch.Tensor,
        *,
        num_steps_per_item: torch.Tensor,
        ode_steps: int = 16,
        cfg_scale: float = 2.2,
        cfg_rescale: float = 0.70,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample continuous FSQ latents [B, T_max, D_lat] using 2nd-order Heun ODE + Rescaled CFG."""
        bsz = text_seq.shape[0]
        device = text_seq.device
        dtype = next(self.parameters()).dtype
        steps_clamped = num_steps_per_item.long().clamp(2, self.cfg.max_steps)
        t_max = int(steps_clamped.max().item())

        z_mask = torch.arange(t_max, device=device).unsqueeze(0) < steps_clamped.unsqueeze(1)
        z = torch.randn((bsz, t_max, self.cfg.latent_dim), device=device, dtype=dtype, generator=generator)

        text_seq = text_seq.to(dtype)
        text_glob = text_glob.to(dtype)
        meta_vec = meta_vec.to(dtype)

        def _guided_v(z_in: torch.Tensor, t_val: float) -> torch.Tensor:
            t_vec = torch.full((bsz,), t_val, device=device, dtype=dtype)
            if abs(cfg_scale - 1.0) < 1e-4:
                return self.forward(z_in, t_vec, text_seq, text_mask, text_glob, meta_vec, z_mask=z_mask)
            # Batched cond + uncond in a single forward pass!
            z_2 = torch.cat([z_in, z_in], dim=0)
            t_2 = torch.cat([t_vec, t_vec], dim=0)
            ts_2 = torch.cat([text_seq, text_seq], dim=0)
            tm_2 = torch.cat([text_mask, text_mask], dim=0)
            tg_2 = torch.cat([text_glob, text_glob], dim=0)
            mv_2 = torch.cat([meta_vec, meta_vec], dim=0)
            zm_2 = torch.cat([z_mask, z_mask], dim=0)
            um_2 = torch.cat([torch.zeros(bsz, device=device, dtype=torch.bool), torch.ones(bsz, device=device, dtype=torch.bool)])
            v_2 = self.forward(z_2, t_2, ts_2, tm_2, tg_2, mv_2, z_mask=zm_2, uncond_mask=um_2)
            v_c, v_u = v_2[:bsz], v_2[bsz:]
            v_cfg = v_u + cfg_scale * (v_c - v_u)
            if cfg_rescale > 0.0:
                # Lin et al. CFG std-rescaling: keeps sharp sign specificity without inflating arm/hand scale!
                std_c = v_c.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                std_cfg = v_cfg.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                v_rescaled = v_cfg.float() * (std_c / std_cfg)
                v_cfg = ((1.0 - cfg_rescale) * v_cfg.float() + cfg_rescale * v_rescaled).to(v_c.dtype)
            return v_cfg

        ts = torch.linspace(0.0, 1.0, ode_steps + 1, device=device)
        for i in range(ode_steps):
            t0 = float(ts[i].item())
            t1 = float(ts[i + 1].item())
            dt = t1 - t0
            v0 = _guided_v(z, t0)
            z_euler = z + dt * v0
            if i < ode_steps - 1:
                v1 = _guided_v(z_euler, t1)
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z_euler

        return z.float(), z_mask


def save_flow_checkpoint(
    model: ASLFlowPoseGenerator,
    ema_state: dict[str, torch.Tensor] | None,
    out_path: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "asl_puppet.flow_pose_generator.v1",
        "config": model.cfg.to_dict(),
        "state_dict": model.state_dict(),
        "ema_state_dict": ema_state,
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, p)


def load_flow_checkpoint(
    ckpt_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> tuple[ASLFlowPoseGenerator, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = FlowGeneratorConfig.from_dict(ckpt["config"])
    model = ASLFlowPoseGenerator(cfg).to(device).eval()
    sd = ckpt.get("ema_state_dict") if (use_ema and ckpt.get("ema_state_dict")) else ckpt["state_dict"]
    model.load_state_dict(sd)
    return model, ckpt.get("extra_meta", {})
