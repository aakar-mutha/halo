"""Factored per-part Finite Scalar Quantization (FSQ) motion tokenizer for ASL Puppet.

Splits canonical 123-point poses into four local coordinate spaces so handshapes and facial
non-manual markers (NMMs) never get washed out by global wrist/head translation:
  - ``body``  (13 pts, 26 dims): canonical shoulder-centered upper body (carries ASL location & path)
  - ``lhand`` (20 pts, 40 dims): left fingers relative to left wrist (100% pure handshape & palm orientation)
  - ``rhand`` (20 pts, 40 dims): right fingers relative to right wrist (100% pure handshape & palm orientation)
  - ``face``  (68 pts, 136 dims): face landmarks relative to nose tip (100% pure NMMs & head yaw/tilt)

Serializes discrete codes to plain ASCII tokens (``B000..B511 L000..L511 R000..R511 F000..F287``)
so Halo post-trains ``Ministral-3-8B`` with zero vocabulary/embedding resizing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asl_puppet.data.pose_schema import (
    IDX_LWRIST,
    IDX_NOSE,
    IDX_RWRIST,
    SLICE_BODY,
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
    compute_palm_facing,
    extract_facial_nmm,
)

PART_NAMES = ("body", "lhand", "rhand", "face")
PART_PREFIX = {"body": "B", "lhand": "L", "rhand": "R", "face": "F"}
PART_DIMS = {"body": 26, "lhand": 40, "rhand": 40, "face": 136}

# Fingertip indices within the 20 non-wrist hand joints (original 4, 8, 12, 16, 20 shifted by -1)
_HAND_TIP_INDICES = (3, 7, 11, 15, 19)
# Eyebrow (17..26) + mouth (48..67) indices within the 68-pt face
_FACE_NMM_INDICES = tuple(range(17, 27)) + tuple(range(48, 68))

_MOTION_TAG_RE = re.compile(r"<motion>(.*?)</motion>", re.DOTALL | re.IGNORECASE)
_TUPLE_RE = re.compile(r"B(\d+)\s+L(\d+)\s+R(\d+)\s+F(\d+)")


@dataclass(frozen=True)
class FSQConfig:
    """Architecture and codebook configuration for FactoredASLTokenizer."""

    stride: int = 3  # 15 FPS / 3 = 5 Hz motion tokens
    hidden_dim: int = 192
    body_levels: tuple[int, ...] = (8, 8, 8)   # 512 codes
    lhand_levels: tuple[int, ...] = (8, 8, 8)  # 512 codes
    rhand_levels: tuple[int, ...] = (8, 8, 8)  # 512 codes
    face_levels: tuple[int, ...] = (8, 6, 6)   # 288 codes

    def levels_for(self, part: str) -> tuple[int, ...]:
        return getattr(self, f"{part}_levels")

    def codebook_size(self, part: str) -> int:
        return int(math.prod(self.levels_for(part)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stride": self.stride,
            "hidden_dim": self.hidden_dim,
            "body_levels": list(self.body_levels),
            "lhand_levels": list(self.lhand_levels),
            "rhand_levels": list(self.rhand_levels),
            "face_levels": list(self.face_levels),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FSQConfig:
        return cls(
            stride=int(d.get("stride", 3)),
            hidden_dim=int(d.get("hidden_dim", 192)),
            body_levels=tuple(int(x) for x in d.get("body_levels", (8, 8, 8))),
            lhand_levels=tuple(int(x) for x in d.get("lhand_levels", (8, 8, 8))),
            rhand_levels=tuple(int(x) for x in d.get("rhand_levels", (8, 8, 8))),
            face_levels=tuple(int(x) for x in d.get("face_levels", (8, 6, 6))),
        )


def split_canonical_parts(xy: torch.Tensor) -> dict[str, torch.Tensor]:
    """Convert canonical [..., T, 123, 2] pose tensor into 4 factored local feature tensors [..., T, D]."""
    body = xy[..., SLICE_BODY, :]  # [..., T, 13, 2]
    lhand_raw = xy[..., SLICE_LHAND, :]  # [..., T, 21, 2]
    rhand_raw = xy[..., SLICE_RHAND, :]  # [..., T, 21, 2]
    face_raw = xy[..., SLICE_FACE, :]  # [..., T, 68, 2]

    lhand_local = lhand_raw[..., 1:, :] - lhand_raw[..., 0:1, :]  # [..., T, 20, 2]
    rhand_local = rhand_raw[..., 1:, :] - rhand_raw[..., 0:1, :]  # [..., T, 20, 2]
    face_local = face_raw - face_raw[..., 30:31, :]  # nose tip = index 30

    lead = xy.shape[:-2]
    return {
        "body": body.reshape(*lead, 26),
        "lhand": lhand_local.reshape(*lead, 40),
        "rhand": rhand_local.reshape(*lead, 40),
        "face": face_local.reshape(*lead, 136),
    }


def merge_canonical_parts(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reassemble 4 factored local tensors [..., T, D] back into canonical [..., T, 123, 2]."""
    lead = parts["body"].shape[:-1]
    body = parts["body"].reshape(*lead, 13, 2)
    lhand_local = parts["lhand"].reshape(*lead, 20, 2)
    rhand_local = parts["rhand"].reshape(*lead, 20, 2)
    face_local = parts["face"].reshape(*lead, 68, 2)

    lwrist = body[..., IDX_LWRIST : IDX_LWRIST + 1, :]
    rwrist = body[..., IDX_RWRIST : IDX_RWRIST + 1, :]
    nose = body[..., IDX_NOSE : IDX_NOSE + 1, :]

    lhand = torch.cat([lwrist, lwrist + lhand_local], dim=-2)
    rhand = torch.cat([rwrist, rwrist + rhand_local], dim=-2)
    face = nose + face_local
    return torch.cat([body, lhand, rhand, face], dim=-2)


class FiniteScalarQuantizer(nn.Module):
    """Finite Scalar Quantization (Mentzer et al., ICLR 2024): collapse-free discrete bottleneck."""

    def __init__(self, levels: tuple[int, ...]) -> None:
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.dim = len(self.levels)
        self.codebook_size = int(math.prod(self.levels))

        levels_t = torch.tensor(self.levels, dtype=torch.float32)
        basis = torch.cumprod(torch.tensor([1, *self.levels[:-1]], dtype=torch.long), dim=0)
        self.register_buffer("_levels", levels_t, persistent=False)
        self.register_buffer("_basis", basis, persistent=False)

    def _bound(self, z: torch.Tensor) -> torch.Tensor:
        eps = 1e-3
        half_l = (self._levels - 1.0) * (1.0 - eps) / 2.0
        offset = torch.where(self._levels % 2 == 1, 0.0, 0.5)
        shift = torch.tan(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        bounded = self._bound(z)
        quantized = bounded + (torch.round(bounded) - bounded).detach()
        half_width = self._levels // 2
        return quantized / half_width

    def codes_to_indices(self, z_q: torch.Tensor) -> torch.Tensor:
        half_width = self._levels // 2
        shifted = torch.round(z_q * half_width + half_width).long()
        shifted = torch.clamp(shifted, min=torch.zeros_like(shifted), max=(self._levels.long() - 1))
        return (shifted * self._basis).sum(dim=-1)

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        indices = torch.clamp(indices.long(), 0, self.codebook_size - 1)
        levels_long = self._levels.long()
        digits = (indices.unsqueeze(-1) // self._basis) % levels_long
        half_width = self._levels // 2
        return (digits.float() - half_width) / half_width

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_q = self.quantize(z)
        indices = self.codes_to_indices(z_q)
        return z_q, indices


class _ResConv1dBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class PartFSQAutoencoder(nn.Module):
    """Temporal 1D-CNN encoder + FSQ bottleneck + transposed-conv decoder for one body part.

    Stores per-channel ``in_mean`` and ``in_std`` buffers so low-amplitude signals (like facial
    eyebrow raises and head yaw) train at unit variance without collapsing the FSQ codebook.
    """

    def __init__(self, in_dim: int, levels: tuple[int, ...], *, stride: int = 3, hidden_dim: int = 192) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.stride = stride
        self.fsq = FiniteScalarQuantizer(levels)
        latent_dim = len(levels)

        self.register_buffer("in_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(in_dim, dtype=torch.float32))

        self.encoder = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
            _ResConv1dBlock(hidden_dim, dilation=1),
            _ResConv1dBlock(hidden_dim, dilation=2),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=stride, stride=stride),
            _ResConv1dBlock(hidden_dim, dilation=1),
            nn.Conv1d(hidden_dim, latent_dim, kernel_size=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(latent_dim, hidden_dim, kernel_size=1),
            _ResConv1dBlock(hidden_dim, dilation=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=stride, stride=stride),
            _ResConv1dBlock(hidden_dim, dilation=2),
            _ResConv1dBlock(hidden_dim, dilation=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, in_dim, kernel_size=3, padding=1),
        )

    def set_norm_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.in_mean.copy_(mean.to(self.in_mean.device, dtype=torch.float32))
        self.in_std.copy_(std.to(self.in_std.device, dtype=torch.float32).clamp_min(1e-3))

    def _pad_to_stride(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        t_orig = x.shape[1]
        rem = t_orig % self.stride
        if rem == 0:
            return x, t_orig
        pad = self.stride - rem
        last = x[:, -1:, :].expand(-1, pad, -1)
        return torch.cat([x, last], dim=1), t_orig

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, T, D] -> (z_q [B, T', L], indices [B, T'])."""
        x_norm = (x - self.in_mean) / self.in_std
        x_pad, _ = self._pad_to_stride(x_norm)
        h = self.encoder(x_pad.transpose(1, 2)).transpose(1, 2)
        return self.fsq(h)

    def decode_codes(self, z_q: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        out_norm = self.decoder(z_q.transpose(1, 2)).transpose(1, 2)
        if target_len is not None:
            out_norm = out_norm[:, :target_len, :]
        return out_norm * self.in_std + self.in_mean

    def decode_indices(self, indices: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        z_q = self.fsq.indices_to_codes(indices)
        return self.decode_codes(z_q, target_len=target_len)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = (x - self.in_mean) / self.in_std
        x_pad, t_orig = self._pad_to_stride(x_norm)
        h = self.encoder(x_pad.transpose(1, 2)).transpose(1, 2)
        z_q, indices = self.fsq(h)
        recon = self.decode_codes(z_q, target_len=t_orig)
        return recon, indices


class FactoredASLTokenizer(nn.Module):
    """Four-part FSQ tokenizer (body, lhand, rhand, face) with ASCII string encode/decode."""

    def __init__(self, config: FSQConfig | None = None) -> None:
        super().__init__()
        self.config = config or FSQConfig()
        self.parts = nn.ModuleDict(
            {
                name: PartFSQAutoencoder(
                    PART_DIMS[name],
                    self.config.levels_for(name),
                    stride=self.config.stride,
                    hidden_dim=self.config.hidden_dim,
                )
                for name in PART_NAMES
            }
        )
        # Prebuild per-feature loss weights (2x on fingertips & face eyebrows/lips to prevent averaging)
        self._loss_weights = self._build_loss_weights()

    def _build_loss_weights(self) -> dict[str, torch.Tensor]:
        weights: dict[str, torch.Tensor] = {}
        weights["body"] = torch.ones(26, dtype=torch.float32)

        hw = torch.ones((20, 2), dtype=torch.float32)
        for ti in _HAND_TIP_INDICES:
            hw[ti] = 2.0
        weights["lhand"] = hw.reshape(40)
        weights["rhand"] = hw.reshape(40)

        fw = torch.ones((68, 2), dtype=torch.float32)
        for fi in _FACE_NMM_INDICES:
            fw[fi] = 2.0
        weights["face"] = fw.reshape(136)
        return weights

    def forward(self, xy: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run full round-trip on [B, T, 123, 2]. Returns (recon_xy, target_parts, recon_parts, indices_dict)."""
        target_parts = split_canonical_parts(xy)
        recon_parts: dict[str, torch.Tensor] = {}
        indices: dict[str, torch.Tensor] = {}
        for name in PART_NAMES:
            recon_parts[name], indices[name] = self.parts[name](target_parts[name])
        recon_xy = merge_canonical_parts(recon_parts)
        return recon_xy, target_parts, recon_parts, indices

    def fit_norm_stats(self, clips_xy: list[np.ndarray]) -> None:
        """Compute per-part channel mean/std on training clips so every part (including face NMMs) has unit scale."""
        buckets: dict[str, list[np.ndarray]] = {name: [] for name in PART_NAMES}
        for xy in clips_xy:
            t = torch.from_numpy(np.asarray(xy, dtype=np.float32))
            parts = split_canonical_parts(t)
            for name in PART_NAMES:
                buckets[name].append(parts[name].numpy())
        for name in PART_NAMES:
            cat = np.concatenate(buckets[name], axis=0)  # [TotalFrames, D]
            mean = torch.from_numpy(cat.mean(axis=0).astype(np.float32))
            # Use a robust floor (at least 10% of part median std) so near-constant dims don't explode
            raw_std = cat.std(axis=0).astype(np.float32)
            floor = max(float(np.median(raw_std)) * 0.15, 1e-3)
            std = torch.from_numpy(np.maximum(raw_std, floor))
            self.parts[name].set_norm_stats(mean, std)

    @staticmethod
    def _extract_facial_nmm_torch(face_flat: torch.Tensor) -> torch.Tensor:
        """Differentiable [B, T, 5] facial NMM vector (brow_raise, brow_furrow, mouth_open, head_yaw, head_roll)."""
        f = face_flat.reshape(*face_flat.shape[:-1], 68, 2)
        reye_c = f[..., 36:42, :].mean(dim=-2)
        leye_c = f[..., 42:48, :].mean(dim=-2)
        eye_vec = leye_c - reye_c
        iod = torch.linalg.norm(eye_vec, dim=-1).clamp_min(1e-3)

        rbrow_c = f[..., 17:22, :].mean(dim=-2)
        lbrow_c = f[..., 22:27, :].mean(dim=-2)
        brow_raise = 0.5 * ((reye_c[..., 1] - rbrow_c[..., 1]) + (leye_c[..., 1] - lbrow_c[..., 1])) / iod
        brow_furrow = -torch.linalg.norm(f[..., 22, :] - f[..., 21, :], dim=-1) / iod

        mouth_h = 0.5 * (
            torch.linalg.norm(f[..., 62, :] - f[..., 66, :], dim=-1)
            + torch.linalg.norm(f[..., 63, :] - f[..., 65, :], dim=-1)
        )
        mouth_open = mouth_h / iod

        eye_mid = 0.5 * (reye_c + leye_c)
        head_yaw = (f[..., 30, 0] - eye_mid[..., 0]) / iod
        head_roll = torch.atan2(eye_vec[..., 1], eye_vec[..., 0].clamp_min(1e-3))
        return torch.stack([brow_raise, brow_furrow, mouth_open, head_yaw, head_roll], dim=-1)

    def compute_loss(
        self,
        target_parts: dict[str, torch.Tensor],
        recon_parts: dict[str, torch.Tensor],
        mask: torch.Tensor | None = None,
        *,
        vel_weight: float = 0.5,
        nmm_weight: float = 1.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Standardized weighted L1 position + L1 velocity + explicit facial NMM loss."""
        part_mult = {"body": 1.0, "lhand": 1.5, "rhand": 1.5, "face": 1.2}
        total = torch.tensor(0.0, device=target_parts["body"].device)
        logs: dict[str, float] = {}

        for name in PART_NAMES:
            std = self.parts[name].in_std
            tgt = target_parts[name] / std
            rec = recon_parts[name] / std
            w = self._loss_weights[name].to(tgt.device)

            pos_err = (rec - tgt).abs() * w
            if mask is not None:
                m = mask.unsqueeze(-1).float()
                pos_loss = (pos_err * m).sum() / (m.sum() * w.sum()).clamp_min(1.0)
            else:
                pos_loss = pos_err.mean()

            if tgt.shape[1] >= 2:
                vel_err = ((rec[:, 1:] - rec[:, :-1]) - (tgt[:, 1:] - tgt[:, :-1])).abs() * w
                if mask is not None:
                    vm = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).float()
                    vel_loss = (vel_err * vm).sum() / (vm.sum() * w.sum()).clamp_min(1.0)
                else:
                    vel_loss = vel_err.mean()
            else:
                vel_loss = torch.tensor(0.0, device=tgt.device)

            p_loss = pos_loss + vel_weight * vel_loss
            total = total + part_mult[name] * p_loss
            logs[f"{name}_l1"] = float(pos_loss.detach().cpu())
            logs[f"{name}_vel"] = float(vel_loss.detach().cpu())

        # Direct facial NMM supervision (eyebrow raise/furrow, mouth aperture, head yaw/roll)
        nmm_tgt = self._extract_facial_nmm_torch(target_parts["face"])
        nmm_rec = self._extract_facial_nmm_torch(recon_parts["face"])
        nmm_err = (nmm_rec - nmm_tgt).abs()
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            nmm_loss = (nmm_err * m).sum() / (m.sum() * nmm_tgt.shape[-1]).clamp_min(1.0)
        else:
            nmm_loss = nmm_err.mean()
        total = total + nmm_weight * nmm_loss
        logs["face_nmm_l1"] = float(nmm_loss.detach().cpu())

        logs["total_loss"] = float(total.detach().cpu())
        return total, logs

    @torch.no_grad()
    def encode_clip(self, xy_np: np.ndarray) -> dict[str, np.ndarray]:
        """Encode a single canonical clip [T, 123, 2] into integer code arrays [T']."""
        device = next(self.parameters()).device
        t = torch.from_numpy(np.asarray(xy_np, dtype=np.float32)).unsqueeze(0).to(device)
        parts = split_canonical_parts(t)
        out: dict[str, np.ndarray] = {}
        for name in PART_NAMES:
            _, idx = self.parts[name].encode(parts[name])
            out[name] = idx[0].cpu().numpy().astype(np.int32)
        return out

    @torch.no_grad()
    def decode_clip(self, codes: dict[str, np.ndarray], target_len: int | None = None) -> np.ndarray:
        """Decode integer code arrays [T'] back into canonical [T, 123, 2] float32 numpy array."""
        device = next(self.parameters()).device
        decoded: dict[str, torch.Tensor] = {}
        for name in PART_NAMES:
            idx = torch.from_numpy(np.asarray(codes[name], dtype=np.int64)).unsqueeze(0).to(device)
            decoded[name] = self.parts[name].decode_indices(idx, target_len=target_len)
        xy = merge_canonical_parts(decoded)[0].cpu().numpy().astype(np.float32)
        return xy

    def codes_to_text(self, codes: dict[str, np.ndarray]) -> str:
        """Serialize factored discrete codes to plain ASCII ``<motion> B000 L000 R000 F000 | ... </motion>``."""
        t_steps = len(codes["body"])
        chunks = [
            f"B{int(codes['body'][t]):03d} L{int(codes['lhand'][t]):03d} "
            f"R{int(codes['rhand'][t]):03d} F{int(codes['face'][t]):03d}"
            for t in range(t_steps)
        ]
        return "<motion> " + " | ".join(chunks) + " </motion>"

    def text_to_codes(self, text: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Parse plain ASCII motion string back to per-part code arrays + deterministic syntax stats."""
        m = _MOTION_TAG_RE.search(text or "")
        has_tags = m is not None
        inner = m.group(1) if m else (text or "")
        raw_segments = [seg.strip() for seg in inner.split("|") if seg.strip()]

        parsed: dict[str, list[int]] = {name: [] for name in PART_NAMES}
        valid_tuples = 0
        in_range_tuples = 0
        for seg in raw_segments:
            tm = _TUPLE_RE.search(seg)
            if tm is None:
                continue
            valid_tuples += 1
            vals = [int(tm.group(i)) for i in range(1, 5)]
            ok_range = all(0 <= vals[i] < self.config.codebook_size(PART_NAMES[i]) for i in range(4))
            if ok_range:
                in_range_tuples += 1
            for i, name in enumerate(PART_NAMES):
                cap = self.config.codebook_size(name) - 1
                parsed[name].append(max(0, min(cap, vals[i])))

        codes = {name: np.asarray(parsed[name], dtype=np.int32) for name in PART_NAMES}
        n_raw = max(len(raw_segments), 1)
        stats = {
            "has_tags": 1.0 if has_tags else 0.0,
            "num_steps": float(valid_tuples),
            "valid_tuple_frac": float(valid_tuples / n_raw),
            "in_range_frac": float(in_range_tuples / max(valid_tuples, 1)) if valid_tuples else 0.0,
        }
        return codes, stats


def evaluate_roundtrip_metrics(
    real_clips: list[np.ndarray],
    recon_clips: list[np.ndarray],
    code_records: list[dict[str, np.ndarray]],
    config: FSQConfig,
) -> dict[str, float]:
    """Ceiling Test B metrics: per-part MPJPE (local hands!), palm-facing accuracy, NMM corr, codebook usage."""
    body_errs, lhand_loc_errs, rhand_loc_errs, face_loc_errs = [], [], [], []
    palm_matches: list[float] = []
    brow_corrs: list[float] = []
    yaw_corrs: list[float] = []
    used_codes: dict[str, set[int]] = {name: set() for name in PART_NAMES}

    for real, rec, codes in zip(real_clips, recon_clips, code_records, strict=True):
        t_len = min(len(real), len(rec))
        r = real[:t_len]
        p = rec[:t_len]

        # Body MPJPE
        body_errs.append(float(np.linalg.norm(p[:, SLICE_BODY] - r[:, SLICE_BODY], axis=-1).mean()))

        # Wrist-centered local handshape MPJPE (prevents arm trajectory from hiding blurry fingers)
        r_lh = r[:, SLICE_LHAND][:, 1:] - r[:, SLICE_LHAND][:, 0:1]
        p_lh = p[:, SLICE_LHAND][:, 1:] - p[:, SLICE_LHAND][:, 0:1]
        lhand_loc_errs.append(float(np.linalg.norm(p_lh - r_lh, axis=-1).mean()))

        r_rh = r[:, SLICE_RHAND][:, 1:] - r[:, SLICE_RHAND][:, 0:1]
        p_rh = p[:, SLICE_RHAND][:, 1:] - p[:, SLICE_RHAND][:, 0:1]
        rhand_loc_errs.append(float(np.linalg.norm(p_rh - r_rh, axis=-1).mean()))

        # Nose-centered local face MPJPE
        r_fc = r[:, SLICE_FACE] - r[:, SLICE_FACE][:, 30:31]
        p_fc = p[:, SLICE_FACE] - p[:, SLICE_FACE][:, 30:31]
        face_loc_errs.append(float(np.linalg.norm(p_fc - r_fc, axis=-1).mean()))

        # Palm-facing orientation agreement
        pf_real = compute_palm_facing(r[:, SLICE_LHAND], r[:, SLICE_RHAND])
        pf_rec = compute_palm_facing(p[:, SLICE_LHAND], p[:, SLICE_RHAND])
        palm_matches.append(float(((pf_real >= 0) == (pf_rec >= 0)).mean()))

        # Facial NMM correlation (brow_raise & head_yaw)
        nmm_r = extract_facial_nmm(r[:, SLICE_FACE])
        nmm_p = extract_facial_nmm(p[:, SLICE_FACE])
        for key, bucket in (("brow_raise", brow_corrs), ("head_yaw", yaw_corrs)):
            if np.std(nmm_r[key]) > 1e-4 and np.std(nmm_p[key]) > 1e-4:
                bucket.append(float(np.corrcoef(nmm_r[key], nmm_p[key])[0, 1]))

        for name in PART_NAMES:
            used_codes[name].update(int(x) for x in codes[name])

    metrics = {
        "body_mpjpe": float(np.mean(body_errs)),
        "lhand_local_mpjpe": float(np.mean(lhand_loc_errs)),
        "rhand_local_mpjpe": float(np.mean(rhand_loc_errs)),
        "face_local_mpjpe": float(np.mean(face_loc_errs)),
        "palm_facing_acc": float(np.mean(palm_matches)),
        "nmm_brow_raise_corr": float(np.mean(brow_corrs)) if brow_corrs else 0.0,
        "nmm_head_yaw_corr": float(np.mean(yaw_corrs)) if yaw_corrs else 0.0,
    }
    for name in PART_NAMES:
        metrics[f"{name}_codebook_util"] = float(len(used_codes[name]) / config.codebook_size(name))
    return metrics
