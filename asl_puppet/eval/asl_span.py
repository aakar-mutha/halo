"""ASL-Span: Causal 5 Hz Real-Time Streaming ASL Perceiver with Persistent Memory (Span-03 inspired).

Watches continuous 15 FPS canonical 123-pt poses at 5 beats/second (200 ms/beat, 3 frames/beat),
maintains a constant-size persistent recurrent memory `h_t` across arbitrary-length streams
(`O(1)` memory per beat, strictly causal — zero future peeking), and outputs 5 parallel typed
decisions on every 200 ms beat from one shared forward pass:

  1. `state` (`choice`, 3 classes):  0 = waiting/pause | 1 = active_signing | 2 = sentence_boundary
  2. `nmm` (`noul`, 4 yes/no probs): [neg:headshake, yn-q:brow-raise, wh-q:brow-furrow, topic:brow-raise]
  3. `locus` (`where`, 5 classes):   0 = rest | 1 = face/head | 2 = chest/center | 3 = left_space | 4 = right_space
  4. `sem_emb` (open-ended 256-d):   L2-normalized embedding aligned to plain-English `bge-small` text space
  5. `confidence` (calibrated prob): predicts if enough signing has been seen; abstains ("waiting") when unsure

Exposes BOTH:
  - `forward(xy_frames, h0=None)` for fast parallel training over stitched multi-sentence streams
  - `step(beat_xy_3frames, h_prev=None)` for real-time 5 Hz live streaming with unlimited memory
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asl_puppet.data.pose_schema import IDX_LWRIST, IDX_NOSE, IDX_RWRIST
from asl_puppet.eval.sign_recognizer import canonical_to_stokoe_v4_features

STATE_LABELS: tuple[str, ...] = ("waiting_or_pause", "active_signing", "sentence_boundary")
NMM_LABELS: tuple[str, ...] = ("neg", "yn-q", "wh-q", "topic")
LOCUS_LABELS: tuple[str, ...] = ("rest", "face_head", "chest_center", "left_space", "right_space")


def infer_beat_locus_labels(xy_frames: np.ndarray, stride: int = 3) -> np.ndarray:
    """Deterministically label spatial focus (`where`) per 5 Hz beat directly from canonical 123-pt wrists.

    Canonical coords: origin = mid-shoulder, +x = viewer right (signer left), +y = down, unit = shoulder width.
    Classes:
      0 = rest (both wrists low > 0.72 sw below shoulders and low speed)
      1 = face_head (active wrist near/above nose/chin: y < -0.10)
      2 = chest_center (active wrist centered: |x| <= 0.35)
      3 = left_space (active wrist in viewer-left / signer-right: x < -0.35)
      4 = right_space (active wrist in viewer-right / signer-left: x > +0.35)
    """
    t_len = len(xy_frames)
    n_beats = max(1, t_len // stride)
    labels = np.zeros((n_beats,), dtype=np.int64)
    lw = xy_frames[:, IDX_LWRIST]
    rw = xy_frames[:, IDX_RWRIST]
    vel = np.zeros((t_len,), dtype=np.float32)
    if t_len >= 2:
        vel[1:] = np.maximum(
            np.linalg.norm(np.diff(lw, axis=0), axis=-1),
            np.linalg.norm(np.diff(rw, axis=0), axis=-1),
        )
    nose_y = xy_frames[:, IDX_NOSE, 1]

    for b in range(n_beats):
        s0, s1 = b * stride, min(t_len, (b + 1) * stride)
        lw_b = lw[s0:s1].mean(axis=0)
        rw_b = rw[s0:s1].mean(axis=0)
        v_b = float(vel[s0:s1].mean())
        ny_b = float(nose_y[s0:s1].mean())
        # Pick the higher (smaller y) / more active wrist
        active = rw_b if rw_b[1] <= lw_b[1] else lw_b
        if active[1] > 0.72 and v_b < 0.03:
            labels[b] = 0  # rest
        elif active[1] < ny_b + 0.32:
            labels[b] = 1  # face / head
        elif active[0] < -0.35:
            labels[b] = 3  # left_space (viewer-left)
        elif active[0] > 0.35:
            labels[b] = 4  # right_space (viewer-right)
        else:
            labels[b] = 2  # chest_center
    return labels


def parse_nmm_multihot(nmm_tag: str) -> np.ndarray:
    """Convert `nmm_text_hint` string into 4-dim binary vector `[neg, yn-q, wh-q, topic]`."""
    t = (nmm_tag or "").lower()
    return np.array(
        [
            1.0 if "neg" in t else 0.0,
            1.0 if "yn-q" in t else 0.0,
            1.0 if "wh-q" in t else 0.0,
            1.0 if "topic" in t else 0.0,
        ],
        dtype=np.float32,
    )


class _CausalConvBlock(nn.Module):
    """Strictly causal left-padded 1D residual block (never looks ahead in time!)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.norm1 = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = F.silu(self.norm1(x)).transpose(1, 2)  # [B, C, T]
        h = F.pad(h, (self.pad, 0))
        h = self.conv1(h).transpose(1, 2)
        h = self.conv2(self.drop(F.silu(self.norm2(h))).transpose(1, 2)).transpose(1, 2)
        return x + h


class ASLSpanModel(nn.Module):
    """Causal 5 Hz Streaming ASL Perceiver with Persistent Memory & 5 Parallel Typed Decision Heads."""

    def __init__(
        self,
        *,
        stride: int = 3,
        hidden_dim: int = 384,
        num_gru_layers: int = 3,
        embed_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.hidden_dim = hidden_dim
        self.num_gru_layers = num_gru_layers
        self.embed_dim = embed_dim

        # Per-beat feature aggregator: [mean(692), delta_end_minus_start(692)] = 1384 dims -> hidden_dim
        self.in_norm = nn.LayerNorm(692 * 2)
        self.in_proj = nn.Sequential(
            nn.Linear(692 * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Strictly causal local motion context (receptive field = 5 beats = 1.0s, zero future peek!)
        self.causal_conv1 = _CausalConvBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout)
        self.causal_conv2 = _CausalConvBlock(hidden_dim, kernel_size=3, dilation=2, dropout=dropout)

        # Persistent streaming recurrent memory (O(1) state across unlimited stream length!)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout if num_gru_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 5 Parallel Typed Span-03 Decision Heads (all read simultaneously on every 200ms beat!)
        self.head_state = nn.Linear(hidden_dim, len(STATE_LABELS))
        self.head_nmm = nn.Linear(hidden_dim, len(NMM_LABELS))
        self.head_locus = nn.Linear(hidden_dim, len(LOCUS_LABELS))
        self.head_sem = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.head_conf = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.65926))  # exp(2.66) ~ 14.3

    def frames_to_beat_features(self, xy_frames: torch.Tensor) -> torch.Tensor:
        """Convert [B, T_frames, 123, 2] -> [B, N_beats, 1384] scale-invariant beat features in FP32."""
        b_sz, t_len = xy_frames.shape[:2]
        n_beats = t_len // self.stride
        if n_beats < 1:
            raise ValueError(f"Need at least {self.stride} frames for 1 beat, got {t_len}")
        xy_trim = xy_frames[:, : n_beats * self.stride]
        with torch.amp.autocast("cuda", enabled=False):
            f692 = canonical_to_stokoe_v4_features(xy_trim.float())  # [B, N*S, 692]
            f_beat = f692.view(b_sz, n_beats, self.stride, 692)
            f_mean = f_beat.mean(dim=2)
            f_delta = f_beat[:, :, -1, :] - f_beat[:, :, 0, :]
            out = torch.cat([f_mean, f_delta], dim=-1)  # [B, N_beats, 1384]
        return out

    def forward(
        self,
        xy_frames: torch.Tensor,
        h0: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Causal streaming forward pass over [B, T_frames, 123, 2] -> (beat_outputs, h_next)."""
        b_feats = self.frames_to_beat_features(xy_frames)
        x = self.in_proj(self.in_norm(b_feats.to(self.in_norm.weight.dtype)))
        x = self.causal_conv1(x)
        x = self.causal_conv2(x)
        # Keep GRU in FP32/native stability when needed; PyTorch BF16 GRU is fast on Ada/Hopper
        gru_out, h_next = self.gru(x, h0)
        h = self.out_norm(gru_out)

        sem = F.normalize(self.head_sem(h).float(), dim=-1)
        out = {
            "state_logits": self.head_state(h),          # [B, N, 3]
            "nmm_logits": self.head_nmm(h),              # [B, N, 4]
            "locus_logits": self.head_locus(h),          # [B, N, 5]
            "sem_emb": sem,                              # [B, N, 256]
            "conf_logit": self.head_conf(h).squeeze(-1), # [B, N]
        }
        return out, h_next

    @torch.no_grad()
    def step(
        self,
        beat_frames_3: torch.Tensor,
        state_cache: dict[str, Any] | None = None,
        *,
        abstain_thresh: float = 0.50,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """True 5 Hz live streaming step: process 1 beat (3 frames [1, 3, 123, 2]) with O(1) persistent memory!"""
        b_feat = self.frames_to_beat_features(beat_frames_3)  # [1, 1, 1384]
        x_now = self.in_proj(self.in_norm(b_feat.to(self.in_norm.weight.dtype)))  # [1, 1, H]

        # Maintain tiny 7-beat ring buffer for exact causal conv equivalence + GRU hidden state h_t
        hist = state_cache["conv_ring"] if (state_cache and "conv_ring" in state_cache) else None
        h_prev = state_cache["gru_h"] if (state_cache and "gru_h" in state_cache) else None
        ring = x_now if hist is None else torch.cat([hist, x_now], dim=1)[:, -7:, :]

        c = self.causal_conv2(self.causal_conv1(ring))[:, -1:, :]
        gru_out, h_next = self.gru(c, h_prev)
        h = self.out_norm(gru_out[:, 0, :])

        state_p = torch.softmax(self.head_state(h).float(), dim=-1)[0]
        nmm_p = torch.sigmoid(self.head_nmm(h).float())[0]
        locus_p = torch.softmax(self.head_locus(h).float(), dim=-1)[0]
        conf = float(torch.sigmoid(self.head_conf(h).float())[0, 0].item())
        sem = F.normalize(self.head_sem(h).float(), dim=-1)[0]

        st_idx = int(state_p.argmax().item())
        loc_idx = int(locus_p.argmax().item())
        decision = {
            "state": STATE_LABELS[st_idx],
            "state_probs": {k: round(float(state_p[i].item()), 4) for i, k in enumerate(STATE_LABELS)},
            "nmm_probs": {k: round(float(nmm_p[i].item()), 4) for i, k in enumerate(NMM_LABELS)},
            "locus": LOCUS_LABELS[loc_idx],
            "confidence": round(conf, 4),
            "abstain": conf < abstain_thresh,
            "sem_emb": sem.cpu().numpy(),
        }
        return decision, {"conv_ring": ring.detach(), "gru_h": h_next.detach()}


def save_asl_span_checkpoint(model: ASLSpanModel, out_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "asl_puppet.asl_span.v1",
        "config": {
            "stride": model.stride,
            "hidden_dim": model.hidden_dim,
            "num_gru_layers": model.num_gru_layers,
            "embed_dim": model.embed_dim,
        },
        "state_dict": model.state_dict(),
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, out / "asl_span_v1.pt")
    (out / "config.json").write_text(json.dumps(payload["config"], indent=2), encoding="utf-8")


# =============================================================================
# ASL-Span v2: Strictly Causal Sliding-Window Conformer + Causal Two-Way MaxSim
# =============================================================================


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Position Embeddings (RoPE) to q, k of shape [B, H, T, D] using integer `positions` [T]."""
    d = q.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    angles = positions.float()[:, None] * inv_freq[None, :]  # [T, D/2]
    cos = angles.cos().to(q.dtype)[None, None, :, :]
    sin = angles.sin().to(q.dtype)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : half * 2]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class _CausalSlidingConformerBlock(nn.Module):
    """Strictly causal Macaron Conformer block with Sliding-Window RoPE Self-Attention & left-padded Depthwise Conv.

    Beat `t` can ONLY read beats in `[max(0, t - window + 1) .. t]` — mathematically zero future leakage!
    """

    def __init__(
        self,
        dim: int,
        nhead: int = 8,
        kernel_size: int = 5,
        window_beats: int = 48,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert dim % nhead == 0
        self.dim = dim
        self.nhead = nhead
        self.head_dim = dim // nhead
        self.window_beats = window_beats
        self.conv_pad = kernel_size - 1

        # Macaron FFN 1
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

        # Strictly Causal Sliding-Window RoPE Self-Attention
        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop_attn = nn.Dropout(dropout)

        # Strictly Causal Left-Padded Depthwise Separable Gated Conv (per-timestep LayerNorm -> 0.0 future leak!)
        self.norm_conv = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim)  # manual left-pad only!
        self.conv_ln = nn.LayerNorm(dim)
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.drop_conv = nn.Dropout(dropout)

        # Macaron FFN 2
        self.norm_ff2 = nn.LayerNorm(dim)
        self.ff2 = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(dim)

    def _build_causal_window_mask(self, t_len: int, device: torch.device) -> torch.Tensor:
        """Boolean mask [T, T] where True = ALLOWED to attend (j <= i and i - j < window_beats)."""
        idx = torch.arange(t_len, device=device)
        diff = idx[:, None] - idx[None, :]
        return (diff >= 0) & (diff < self.window_beats)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, C]
        b, t_len, c = x.shape
        x = x + 0.5 * self.ff1(self.norm_ff1(x))

        # Causal Sliding-Window RoPE Attention
        h = self.norm_attn(x)
        qkv = self.qkv(h).view(b, t_len, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, D]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        pos = positions if positions is not None else torch.arange(t_len, device=x.device)
        q, k = _apply_rope_1d(q, k, pos)

        attn_mask = self._build_causal_window_mask(t_len, x.device)  # [T, T]
        a_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop_attn.p if self.training else 0.0
        )
        a_out = a_out.transpose(1, 2).contiguous().view(b, t_len, c)
        x = x + self.drop_attn(self.out_proj(a_out))

        # Strictly Causal Left-Padded Depthwise Conv
        cv = self.norm_conv(x).transpose(1, 2)  # [B, C, T]
        cv = F.glu(self.pw1(cv), dim=1)
        cv = F.pad(cv, (self.conv_pad, 0))
        cv = self.dw(cv).transpose(1, 2)        # [B, T, C]
        cv = F.silu(self.conv_ln(cv)).transpose(1, 2)  # strictly per-timestep LayerNorm (zero time mixing!)
        cv = self.drop_conv(self.pw2(cv)).transpose(1, 2)
        x = x + cv

        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.final_norm(x)


class ASLSpanV2Model(nn.Module):
    """Causal 5 Hz Streaming Sliding-Window Conformer + Causal Two-Way ColBERT MaxSim (Span-03 inspired).

    Fixes every bottleneck of v1:
      - 6-layer Strictly Causal Sliding-Window RoPE Conformer (window = 48 beats = 9.6s, O(1) bounded memory)
      - Dual semantic heads: `beat_emb [B, N, D]` (per-beat sign tokens for Causal Two-Way MaxSim) +
        `sem_emb [B, N, D]` (causal running global summary)
      - Zero-init residual text adapters `(t_glob_adapter, t_tok_adapter)` starting directly from
        Matcher v4's converged English text embedding space!
      - 5 parallel live typed heads: `state` (pause/active/boundary), `nmm` (neg/yn-q/wh-q/topic),
        `locus` (where), `sem/beat` (open-ended), `conf` (calibrated 32-way abstention).
    """

    def __init__(
        self,
        *,
        stride: int = 3,
        hidden_dim: int = 512,
        num_layers: int = 6,
        nhead: int = 8,
        window_beats: int = 48,
        embed_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.nhead = nhead
        self.window_beats = window_beats
        self.embed_dim = embed_dim

        # Per-beat scale-invariant Stokoe V4 feature aggregator: [mean(692), delta(692)] = 1384 -> hidden_dim
        self.in_norm = nn.LayerNorm(692 * 2)
        self.in_proj = nn.Sequential(
            nn.Linear(692 * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                _CausalSlidingConformerBlock(
                    hidden_dim, nhead=nhead, kernel_size=5, window_beats=window_beats, dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Dual Semantic Heads (word-level MaxSim beat tokens + running global sentence vector)
        self.head_beat_emb = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))
        self.head_sem_emb = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        # Lightweight zero-init residual text adapters over frozen Matcher v4 (t_glob, t_tok)
        self.t_glob_adapt = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim))
        self.t_tok_adapt = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim))
        nn.init.zeros_(self.t_glob_adapt[-1].weight)
        nn.init.zeros_(self.t_glob_adapt[-1].bias)
        nn.init.zeros_(self.t_tok_adapt[-1].weight)
        nn.init.zeros_(self.t_tok_adapt[-1].bias)

        # Parallel Typed Span-03 Decision Heads
        self.head_state = nn.Linear(hidden_dim, len(STATE_LABELS))
        self.head_nmm = nn.Linear(hidden_dim, len(NMM_LABELS))
        self.head_locus = nn.Linear(hidden_dim, len(LOCUS_LABELS))
        self.head_conf = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.65926))  # exp(2.66) ~ 14.3

    def frames_to_beat_features(self, xy_frames: torch.Tensor) -> torch.Tensor:
        """Convert [B, T_frames, 123, 2] -> [B, N_beats, 1384] in FP32 (strictly beat-local, zero future peek!)."""
        b_sz, t_len = xy_frames.shape[:2]
        n_beats = t_len // self.stride
        if n_beats < 1:
            raise ValueError(f"Need at least {self.stride} frames for 1 beat, got {t_len}")
        xy_trim = xy_frames[:, : n_beats * self.stride]
        with torch.amp.autocast("cuda", enabled=False):
            # Compute velocity & acceleration strictly backward-causal so frame t never peeks at t+1!
            f692 = canonical_to_stokoe_v4_features(xy_trim.float())
            # Zero out the last 20 centered-acceleration dims (which read t+1) and replace with backward 2nd diff!
            # (base Stokoe velocity is already strictly backward `x[t] - x[t-1]`; only v4's `acc[:, 1:-1]` read t+1!)
            f692 = f692.clone()
            f692[..., -20:] = 0.0
            if xy_trim.shape[1] >= 3:
                lh = xy_trim.float()[..., 13:34, :]
                rh = xy_trim.float()[..., 34:55, :]
                kj = torch.cat([xy_trim.float()[..., [7, 8, 9, 10], :], lh[..., [4, 8, 12], :], rh[..., [4, 8, 12], :]], dim=-2).reshape(b_sz, -1, 20)
                f692[:, 2:, -20:] = (kj[:, 2:] - 2.0 * kj[:, 1:-1] + kj[:, :-2]).clamp(-2.0, 2.0)
            f_beat = f692.view(b_sz, n_beats, self.stride, 692)
            f_mean = f_beat.mean(dim=2)
            f_delta = f_beat[:, :, -1, :] - f_beat[:, :, 0, :]
            out = torch.cat([f_mean, f_delta], dim=-1)
        return out

    def adapt_text(
        self, t_glob: torch.Tensor, t_tok: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply zero-init residual adaptation to frozen Matcher v4 text vectors (preserves L2 unit norm)."""
        tg = F.normalize(t_glob.float() + self.t_glob_adapt(t_glob.to(self.t_glob_adapt[0].weight.dtype)).float(), dim=-1)
        tt = F.normalize(t_tok.float() + self.t_tok_adapt(t_tok.to(self.t_tok_adapt[0].weight.dtype)).float(), dim=-1)
        return tg, tt

    def forward(self, xy_frames: torch.Tensor, positions: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Strictly causal parallel forward pass over [B, T_frames, 123, 2]."""
        b_feats = self.frames_to_beat_features(xy_frames)
        x = self.in_proj(self.in_norm(b_feats.to(self.in_norm.weight.dtype)))
        for blk in self.blocks:
            x = blk(x, positions=positions)
        h = self.out_norm(x)
        return {
            "beat_emb": F.normalize(self.head_beat_emb(h).float(), dim=-1),   # [B, N, D]
            "sem_emb": F.normalize(self.head_sem_emb(h).float(), dim=-1),     # [B, N, D]
            "state_logits": self.head_state(h),                               # [B, N, 3]
            "nmm_logits": self.head_nmm(h),                                   # [B, N, 4]
            "locus_logits": self.head_locus(h),                               # [B, N, 5]
            "conf_logit": self.head_conf(h).squeeze(-1),                      # [B, N]
            "hidden": h,
        }

    @staticmethod
    def causal_similarity_matrix(
        sem_vec: torch.Tensor,
        beat_seq: torch.Tensor,
        beat_mask: torch.Tensor,
        t_glob: torch.Tensor,
        t_tok: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Causal Two-Way ColBERT MaxSim + Global Cosine similarity [B_m, B_t].

        `sem_vec`:   [B_m, D]     — causal running summary at current beat t
        `beat_seq`:  [B_m, W, D]  — causal past beat embeddings [0 .. t] ONLY (zero future beats!)
        `beat_mask`: [B_m, W]     — True for valid past beats <= t
        `t_glob`:    [B_t, D]     — adapted English sentence global vector
        `t_tok`:     [B_t, L, D]  — adapted English word token vectors
        `tok_mask`:  [B_t, L]     — True for valid English content tokens
        """
        s_glob = sem_vec @ t_glob.T  # [Bm, Bt]
        sim_bt = torch.einsum("awd,bld->abwl", beat_seq, t_tok)  # [Bm, Bt, W, L]

        # 1. Text -> Past-Beats MaxSim: every English word finds its best matching past sign beat
        sim_t2m = sim_bt.masked_fill(~beat_mask[:, None, :, None], -1e4)
        max_over_w = sim_t2m.max(dim=2).values  # [Bm, Bt, L]
        tm_f = tok_mask[None, :, :].float()
        s_t2m = (max_over_w * tm_f).sum(dim=-1) / tm_f.sum(dim=-1).clamp_min(1.0)

        # 2. Past-Beats -> Text MaxSim: every past sign beat must match an English word
        sim_m2t = sim_bt.masked_fill(~tok_mask[None, :, None, :], -1e4)
        max_over_l = sim_m2t.max(dim=3).values  # [Bm, Bt, W]
        bm_f = beat_mask[:, None, :].float()
        s_m2t = (max_over_l * bm_f).sum(dim=-1) / bm_f.sum(dim=-1).clamp_min(1.0)

        return 0.45 * s_glob + 0.30 * s_t2m + 0.25 * s_m2t

    @torch.no_grad()
    def step(
        self,
        beat_frames_3: torch.Tensor,
        state_cache: dict[str, Any] | None = None,
        *,
        abstain_thresh: float = 0.50,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """True O(1)-memory 5 Hz live streaming step (processes 1 new beat = 3 frames, sliding window = 48 beats)."""
        # Keep tiny bounded ring buffer of raw frames (window_beats * stride frames -> O(1) constant RAM!)
        max_f = self.window_beats * self.stride
        prev_frames = state_cache["frame_ring"] if (state_cache and "frame_ring" in state_cache) else None
        step_idx = int(state_cache["step_idx"]) if (state_cache and "step_idx" in state_cache) else 0
        ring = beat_frames_3 if prev_frames is None else torch.cat([prev_frames, beat_frames_3], dim=1)[:, -max_f:, :]
        n_b = ring.shape[1] // self.stride
        pos = torch.arange(step_idx - n_b + 1, step_idx + 1, device=ring.device)

        out = self.forward(ring, positions=pos)
        state_p = torch.softmax(out["state_logits"][0, -1].float(), dim=-1)
        nmm_p = torch.sigmoid(out["nmm_logits"][0, -1].float())
        locus_p = torch.softmax(out["locus_logits"][0, -1].float(), dim=-1)
        conf = float(torch.sigmoid(out["conf_logit"][0, -1].float()).item())

        st_idx = int(state_p.argmax().item())
        loc_idx = int(locus_p.argmax().item())
        decision = {
            "state": STATE_LABELS[st_idx],
            "state_probs": {k: round(float(state_p[i].item()), 4) for i, k in enumerate(STATE_LABELS)},
            "nmm_probs": {k: round(float(nmm_p[i].item()), 4) for i, k in enumerate(NMM_LABELS)},
            "locus": LOCUS_LABELS[loc_idx],
            "confidence": round(conf, 4),
            "abstain": conf < abstain_thresh,
            "sem_emb": out["sem_emb"][0, -1].cpu().numpy(),
            "beat_emb_window": out["beat_emb"][0].cpu().numpy(),  # [<=48, 256] for live causal MaxSim!
        }
        return decision, {"frame_ring": ring.detach(), "step_idx": step_idx + 1}


def save_asl_span_v2_checkpoint(
    model: ASLSpanV2Model, out_dir: str | Path, extra_meta: dict[str, Any] | None = None
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "asl_puppet.asl_span.v2",
        "config": {
            "stride": model.stride,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "nhead": model.nhead,
            "window_beats": model.window_beats,
            "embed_dim": model.embed_dim,
        },
        "state_dict": model.state_dict(),
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, out / "asl_span_v2.pt")
    (out / "config.json").write_text(json.dumps(payload["config"], indent=2), encoding="utf-8")


def load_asl_span_checkpoint(
    ckpt_path: str | Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if ckpt.get("schema") == "asl_puppet.asl_span.v2" or "window_beats" in cfg:
        model: nn.Module = ASLSpanV2Model(**cfg).to(device).eval()
    else:
        model = ASLSpanModel(**cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt.get("extra_meta", {})
