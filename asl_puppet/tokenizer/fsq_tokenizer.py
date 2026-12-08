"""Factored 6-part Finite Scalar Quantization (FSQ) motion tokenizer for ASL Puppet.

Splits canonical 123-point poses into six independent coordinate spaces so wrist trajectories
(ASL location + movement), handshapes, and facial non-manual markers (NMMs) never interfere
or get washed out by near-static torso landmarks:
  - ``torso`` (9 pts, 18 dims): nose, eyes, ears, shoulders, hips (role shift & torso lean)
  - ``larm``  (2 pts,  4 dims): left elbow + left wrist (ASL location & movement path)
  - ``rarm``  (2 pts,  4 dims): right elbow + right wrist (ASL location & movement path)
  - ``lhand`` (20 pts, 40 dims): left fingers relative to left wrist (handshape & palm orientation)
  - ``rhand`` (20 pts, 40 dims): right fingers relative to right wrist (handshape & palm orientation)
  - ``face``  (68 pts, 136 dims): face landmarks relative to nose tip (NMMs & head yaw/tilt)

Normalization strategy (fixes Run 2 wrist collapse):
  - ``torso``, ``larm``, ``rarm``, ``lhand``, ``rhand`` use **uniform scalar scale** per part
    (zero-mean per channel, divided by a single scalar RMS std) so static joints never get
    artificially up-weighted relative to high-motion wrists/fingertips.
  - ``face`` alone uses per-channel standardization (with a robust floor) because brow/lid/lip
    amplitudes are ~10x smaller than the jaw contour.

Compact Tekken-aligned ASCII serialization (zero vocab resize for Ministral-3-8B):
  - Each 5 Hz step is 11 ASCII chars separated by a space:
      ``<T><LA><RA><LH><RH><F>``
    where ``<T>`` is 1 letter (``a-zA-Z``, up to 52 torso codes; ``' <letter>'`` is 1 Tekken token)
    and each of ``<LA>, <RA>, <LH>, <RH>, <F>`` is 2 chars ``<digit><letter>`` (``0-9`` x ``a-zA-Z``
    = 520 codes; digits never merge with letters in Tekken's regex).
  - Exact token rate on Ministral-3 Tekken: **11.00 tokens/step = 55.0 tokens/sec** at 5 Hz
    (down from 86 tok/sec in the 4-part ``B### L### R### F### |`` format, with 0 cross-part merges).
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
    IDX_LELBOW,
    IDX_LWRIST,
    IDX_NOSE,
    IDX_RELBOW,
    IDX_RWRIST,
    SLICE_BODY,
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
    _headshake_score,
    compute_palm_facing,
    extract_facial_nmm,
)

PART_NAMES = ("torso", "larm", "rarm", "lhand", "rhand", "face")
PART_DIMS = {"torso": 18, "larm": 4, "rarm": 4, "lhand": 40, "rhand": 40, "face": 136}

# Indices inside the 13-point upper-body slice (0..12)
TORSO_BODY_INDICES = (0, 1, 2, 3, 4, 5, 6, 11, 12)  # nose, eyes, ears, shoulders, hips
HEAD_BODY_INDICES = (0, 1, 2, 3, 4)                # nose, leye, reye, lear, rear (head motion anchor)
LARM_BODY_INDICES = (IDX_LELBOW, IDX_LWRIST)        # (7, 9)
RARM_BODY_INDICES = (IDX_RELBOW, IDX_RWRIST)        # (8, 10)

# Fingertip indices within the 20 non-wrist hand joints (original 4, 8, 12, 16, 20 shifted by -1)
_HAND_TIP_INDICES = (3, 7, 11, 15, 19)
# Eyebrow (17..26) + mouth (48..67) indices within the 68-pt face
_FACE_NMM_INDICES = tuple(range(17, 27)) + tuple(range(48, 68))

# Tekken-aligned alphabet: every ' <letter>' is 1 token (52/52) and every '<digit><letter>' is 2 tokens (520 codes)
_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LETTER_TO_INT = {ch: i for i, ch in enumerate(_LETTERS)}
_NUM_LETTERS = len(_LETTERS)  # 52

_MOTION_TAG_RE = re.compile(r"<motion>(.*?)</motion>", re.DOTALL | re.IGNORECASE)
_SIGN_BLOCK_RE = re.compile(r"<sign\s+([^>]*)>(.*?)</sign>", re.DOTALL | re.IGNORECASE)
_SIGN_ATTR_RE = re.compile(r'([a-zA-Z_]+)\s*=\s*"([^"]*)"')
_STEP_TOKEN_RE = re.compile(r"^([a-zA-Z])([0-9])([a-zA-Z])([0-9])([a-zA-Z])([0-9])([a-zA-Z])([0-9])([a-zA-Z])([0-9])([a-zA-Z])$")


@dataclass(frozen=True)
class FSQConfig:
    """Architecture and codebook configuration for FactoredASLTokenizer."""

    stride: int = 3  # 15 FPS / 3 = 5 Hz motion tokens
    hidden_dim: int = 192
    torso_levels: tuple[int, ...] = (4, 4, 3)  # 48 codes (<= 52 -> 1 Tekken token)
    larm_levels: tuple[int, ...] = (8, 8, 8)   # 512 codes (<= 520 -> 2 Tekken tokens)
    rarm_levels: tuple[int, ...] = (8, 8, 8)   # 512 codes (<= 520 -> 2 Tekken tokens)
    lhand_levels: tuple[int, ...] = (8, 8, 8)     # 512 codes (<= 520 -> 2 Tekken tokens)
    rhand_levels: tuple[int, ...] = (8, 8, 8)     # 512 codes (<= 520 -> 2 Tekken tokens)
    face_levels: tuple[int, ...] = (8, 4, 4, 4)   # 512 codes in 4D (yaw, roll, mouth, brow; <= 520 -> 2 Tekken tokens)
    # "base52" (legacy v5) or "axis_aligned" (v6: digit = d0 in 0..L0-1, letter = remaining axes <= 52 -> preserves topology!)
    encoding_mode: str = "base52"

    def __post_init__(self) -> None:
        if self.encoding_mode not in ("base52", "axis_aligned"):
            raise ValueError(f"Unsupported encoding_mode: {self.encoding_mode}")
        if self.codebook_size("torso") > _NUM_LETTERS:
            raise ValueError(f"torso codebook size {self.codebook_size('torso')} exceeds {_NUM_LETTERS}")
        for part in ("larm", "rarm", "lhand", "rhand", "face"):
            lv = self.levels_for(part)
            if self.encoding_mode == "axis_aligned":
                if lv[0] > 10:
                    raise ValueError(f"{part} axis_aligned L0={lv[0]} exceeds 10 digits")
                rest = int(math.prod(lv[1:])) if len(lv) > 1 else 1
                if rest > _NUM_LETTERS:
                    raise ValueError(f"{part} axis_aligned prod(levels[1:])={rest} exceeds {_NUM_LETTERS} letters")
            elif self.codebook_size(part) > 10 * _NUM_LETTERS:
                raise ValueError(f"{part} codebook size {self.codebook_size(part)} exceeds {10 * _NUM_LETTERS}")

    def levels_for(self, part: str) -> tuple[int, ...]:
        return getattr(self, f"{part}_levels")

    def codebook_size(self, part: str) -> int:
        return int(math.prod(self.levels_for(part)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stride": self.stride,
            "hidden_dim": self.hidden_dim,
            "torso_levels": list(self.torso_levels),
            "larm_levels": list(self.larm_levels),
            "rarm_levels": list(self.rarm_levels),
            "lhand_levels": list(self.lhand_levels),
            "rhand_levels": list(self.rhand_levels),
            "face_levels": list(self.face_levels),
            "encoding_mode": self.encoding_mode,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FSQConfig:
        return cls(
            stride=int(d.get("stride", 3)),
            hidden_dim=int(d.get("hidden_dim", 192)),
            torso_levels=tuple(int(x) for x in d.get("torso_levels", (4, 4, 3))),
            larm_levels=tuple(int(x) for x in d.get("larm_levels", (8, 8, 8))),
            rarm_levels=tuple(int(x) for x in d.get("rarm_levels", (8, 8, 8))),
            lhand_levels=tuple(int(x) for x in d.get("lhand_levels", (8, 8, 8))),
            rhand_levels=tuple(int(x) for x in d.get("rhand_levels", (8, 8, 8))),
            face_levels=tuple(int(x) for x in d.get("face_levels", (8, 4, 4, 4))),
            encoding_mode=str(d.get("encoding_mode", "base52")),
        )


def _encode_dl(val: int, *, l0: int | None = None) -> str:
    if l0 is not None:
        return f"{val % l0}{_LETTERS[val // l0]}"
    return f"{val // _NUM_LETTERS}{_LETTERS[val % _NUM_LETTERS]}"


def _decode_dl(digit_ch: str, letter_ch: str, *, l0: int | None = None) -> int:
    if l0 is not None:
        return int(digit_ch) + l0 * _LETTER_TO_INT[letter_ch]
    return int(digit_ch) * _NUM_LETTERS + _LETTER_TO_INT[letter_ch]


def split_canonical_parts(xy: torch.Tensor) -> dict[str, torch.Tensor]:
    """Convert canonical [..., T, 123, 2] pose tensor into 6 factored feature tensors [..., T, D]."""
    body = xy[..., SLICE_BODY, :]        # [..., T, 13, 2]
    lhand_raw = xy[..., SLICE_LHAND, :]  # [..., T, 21, 2]
    rhand_raw = xy[..., SLICE_RHAND, :]  # [..., T, 21, 2]
    face_raw = xy[..., SLICE_FACE, :]    # [..., T, 68, 2]

    torso = body[..., list(TORSO_BODY_INDICES), :]   # [..., T, 9, 2]
    larm = body[..., list(LARM_BODY_INDICES), :]     # [..., T, 2, 2] (lelb, lwri)
    rarm = body[..., list(RARM_BODY_INDICES), :]     # [..., T, 2, 2] (relb, rwri)
    lhand_local = lhand_raw[..., 1:, :] - lhand_raw[..., 0:1, :]  # [..., T, 20, 2]
    rhand_local = rhand_raw[..., 1:, :] - rhand_raw[..., 0:1, :]  # [..., T, 20, 2]
    face_local = face_raw - face_raw[..., 30:31, :]               # nose tip = index 30

    lead = xy.shape[:-2]
    return {
        "torso": torso.reshape(*lead, 18),
        "larm": larm.reshape(*lead, 4),
        "rarm": rarm.reshape(*lead, 4),
        "lhand": lhand_local.reshape(*lead, 40),
        "rhand": rhand_local.reshape(*lead, 40),
        "face": face_local.reshape(*lead, 136),
    }


def merge_canonical_parts(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reassemble 6 factored tensors [..., T, D] back into canonical [..., T, 123, 2]."""
    lead = parts["torso"].shape[:-1]
    torso = parts["torso"].reshape(*lead, 9, 2)
    larm = parts["larm"].reshape(*lead, 2, 2)
    rarm = parts["rarm"].reshape(*lead, 2, 2)
    lhand_local = parts["lhand"].reshape(*lead, 20, 2)
    rhand_local = parts["rhand"].reshape(*lead, 20, 2)
    face_local = parts["face"].reshape(*lead, 68, 2)

    # Reconstruct 13-point upper body in canonical COCO order:
    # 0..6 = torso[0..6], 7 = larm[0], 8 = rarm[0], 9 = larm[1], 10 = rarm[1], 11..12 = torso[7..8]
    body = torch.cat(
        [
            torso[..., :7, :],
            larm[..., 0:1, :],
            rarm[..., 0:1, :],
            larm[..., 1:2, :],
            rarm[..., 1:2, :],
            torso[..., 7:, :],
        ],
        dim=-2,
    )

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
    """Temporal 1D-CNN encoder + FSQ bottleneck + transposed-conv decoder for one body part."""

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
    """Six-part FSQ tokenizer (torso, larm, rarm, lhand, rhand, face) with Tekken-aligned ASCII codes."""

    def __init__(self, config: FSQConfig | None = None) -> None:
        super().__init__()
        self.config = config or FSQConfig()
        # Use lighter hidden_dim for the tiny 4-dim arm and 18-dim torso encoders/decoders
        part_hidden = {
            "torso": min(self.config.hidden_dim, 96),
            "larm": min(self.config.hidden_dim, 128),
            "rarm": min(self.config.hidden_dim, 128),
            "lhand": self.config.hidden_dim,
            "rhand": self.config.hidden_dim,
            "face": self.config.hidden_dim,
        }
        self.parts = nn.ModuleDict(
            {
                name: PartFSQAutoencoder(
                    PART_DIMS[name],
                    self.config.levels_for(name),
                    stride=self.config.stride,
                    hidden_dim=part_hidden[name],
                )
                for name in PART_NAMES
            }
        )
        self._loss_weights = self._build_loss_weights()
        # Data-driven NMM scale buffers (populated in fit_norm_stats) so facial NMM loss matches standardized part scale
        self.register_buffer("nmm_std", torch.tensor([0.05, 0.05, 0.05, 0.10, 0.10], dtype=torch.float32))
        self.register_buffer("nmm_dyn_std", torch.tensor([0.04, 0.04, 0.04, 0.08, 0.08], dtype=torch.float32))

    def _build_loss_weights(self) -> dict[str, torch.Tensor]:
        weights: dict[str, torch.Tensor] = {}
        # Within torso (9 pts: 0..4 head, 5..6 shoulders, 7..8 hips): prioritize head motion (2.5x) over hip crop y (0.5x)
        tw = torch.ones((9, 2), dtype=torch.float32)
        tw[:5] = 2.5
        tw[7:] = 0.5
        weights["torso"] = tw.reshape(18)

        # Within larm / rarm: [elbow_x, elbow_y, wrist_x, wrist_y] -> 3x priority on wrist!
        weights["larm"] = torch.tensor([1.0, 1.0, 3.0, 3.0], dtype=torch.float32)
        weights["rarm"] = torch.tensor([1.0, 1.0, 3.0, 3.0], dtype=torch.float32)

        hw = torch.ones((20, 2), dtype=torch.float32)
        for ti in _HAND_TIP_INDICES:
            hw[ti] = 2.0
        weights["lhand"] = hw.reshape(40)
        weights["rhand"] = hw.reshape(40)

        fw = torch.ones((68, 2), dtype=torch.float32)
        for fi in _FACE_NMM_INDICES:
            fw[fi] = 2.5
        weights["face"] = fw.reshape(136)
        return weights

    def forward(
        self, xy: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run full round-trip on [B, T, 123, 2]. Returns (recon_xy, target_parts, recon_parts, indices_dict)."""
        target_parts = split_canonical_parts(xy)
        recon_parts: dict[str, torch.Tensor] = {}
        indices: dict[str, torch.Tensor] = {}
        for name in PART_NAMES:
            recon_parts[name], indices[name] = self.parts[name](target_parts[name])
        recon_xy = merge_canonical_parts(recon_parts)
        return recon_xy, target_parts, recon_parts, indices

    def fit_norm_stats(self, clips_xy: list[np.ndarray]) -> None:
        """Fit per-part normalization buffers without distorting spatial joint geometry.

        - ``torso``, ``larm``, ``rarm``, ``lhand``, ``rhand``: subtract per-channel mean, divide by a
          SINGLE scalar RMS std for that part so high-motion wrists/fingertips keep their natural
          spatial importance and static joints are never inflated.
        - ``face``: per-channel std (with robust floor) so low-amplitude brow/lid/mouth NMMs do not
          collapse behind jaw contour variance.
        """
        buckets: dict[str, list[np.ndarray]] = {name: [] for name in PART_NAMES}
        for xy in clips_xy:
            t = torch.from_numpy(np.asarray(xy, dtype=np.float32))
            parts = split_canonical_parts(t)
            for name in PART_NAMES:
                buckets[name].append(parts[name].numpy())
        for name in PART_NAMES:
            cat = np.concatenate(buckets[name], axis=0)  # [TotalFrames, D]
            mean = torch.from_numpy(cat.mean(axis=0).astype(np.float32))
            raw_std = cat.std(axis=0).astype(np.float32)
            if name == "face":
                floor = max(float(np.median(raw_std)) * 0.15, 1e-3)
                std = torch.from_numpy(np.maximum(raw_std, floor))
            else:
                rms_std = max(float(np.sqrt(np.mean(raw_std**2))), 1e-3)
                std = torch.full_like(mean, rms_std)
            self.parts[name].set_norm_stats(mean, std)

        # Fit global and within-clip demeaned std for the 5 facial NMM channels [brow_raise, brow_furrow, mouth, yaw, roll]
        nmm_all: list[np.ndarray] = []
        nmm_dyn: list[np.ndarray] = []
        for f_np in buckets["face"]:
            f_t = torch.from_numpy(f_np).unsqueeze(0)  # [1, T, 136]
            nmm_t = self._extract_facial_nmm_torch(f_t)[0].numpy()  # [T, 5]
            nmm_all.append(nmm_t)
            nmm_dyn.append(nmm_t - nmm_t.mean(axis=0, keepdims=True))
        cat_nmm = np.concatenate(nmm_all, axis=0)
        cat_dyn = np.concatenate(nmm_dyn, axis=0)
        self.nmm_std.copy_(torch.from_numpy(np.maximum(cat_nmm.std(axis=0).astype(np.float32), 1e-2)).to(self.nmm_std.device))
        self.nmm_dyn_std.copy_(torch.from_numpy(np.maximum(cat_dyn.std(axis=0).astype(np.float32), 1e-2)).to(self.nmm_dyn_std.device))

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

    @staticmethod
    def _extract_hand_stokoe_torch(hand_flat: torch.Tensor, sign: float) -> torch.Tensor:
        """Differentiable scale-invariant Stokoe handshape features from [B, T, 40] wrist-local hand."""
        h = hand_flat.view(*hand_flat.shape[:-1], 20, 2)  # joints 1..20 relative to wrist (0,0)
        # Joint 9 (middle MCP) is index 8 in the 20 non-wrist hand joints
        palm = torch.linalg.norm(h[..., 8, :], dim=-1, keepdim=True).clamp_min(1e-2)  # [B, T, 1]
        h_norm = (h / palm.unsqueeze(-1)).clamp(-4.5, 4.5)  # [B, T, 20, 2]

        # 15 intra-finger bone unit vectors (3 per finger: 0->1->2->3, 4->5->6->7, 8->9->10->11, 12->13->14->15, 16->17->18->19)
        p_idx = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18]
        c_idx = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
        bv = h[..., c_idx, :] - h[..., p_idx, :]
        bu = bv / torch.linalg.norm(bv, dim=-1, keepdim=True).clamp_min(1e-3)  # [B, T, 15, 2]

        # 4 thumb-to-fingertip pinch distances + 3 adjacent fingertip spreads (normalized by palm)
        # Tips in 0..19 indexing: thumb=3, index=7, middle=11, ring=15, pinky=19
        pinches = [torch.linalg.norm(h[..., 3, :] - h[..., ti, :], dim=-1) / palm.squeeze(-1) for ti in (7, 11, 15, 19)]
        spreads = [
            torch.linalg.norm(h[..., a, :] - h[..., b, :], dim=-1) / palm.squeeze(-1)
            for a, b in ((7, 11), (11, 15), (15, 19))
        ]
        # 2D palm-facing cross normal: index MCP (idx 4) x pinky MCP (idx 16)
        vi = h[..., 4, :]
        vp = h[..., 16, :]
        cross = (vi[..., 0] * vp[..., 1] - vi[..., 1] * vp[..., 0]) / (
            torch.linalg.norm(vi, dim=-1) * torch.linalg.norm(vp, dim=-1) + 1e-4
        )
        pf = (sign * cross).clamp(-1.0, 1.0)
        scalars = torch.stack([*pinches, *spreads, pf], dim=-1)  # [B, T, 8]

        return torch.cat(
            [
                h_norm.reshape(*hand_flat.shape[:-1], 40),
                bu.reshape(*hand_flat.shape[:-1], 30),
                scalars,
            ],
            dim=-1,
        )  # [B, T, 78]

    def compute_loss(
        self,
        target_parts: dict[str, torch.Tensor],
        recon_parts: dict[str, torch.Tensor],
        mask: torch.Tensor | None = None,
        *,
        vel_weight: float = 0.75,
        nmm_weight: float = 2.0,
        hand_geom_weight: float = 0.0,
        hand_part_mult: float = 1.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Weighted L1 position + L1 velocity + facial NMM loss + optional Stokoe handshape geometry loss."""
        part_mult = {
            "torso": 0.9,
            "larm": 2.0,
            "rarm": 2.0,
            "lhand": hand_part_mult,
            "rhand": hand_part_mult,
            "face": 1.2,
        }
        total = torch.tensor(0.0, device=target_parts["torso"].device)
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

        # Direct facial NMM supervision: standardized frame-level + within-clip demeaned dynamic shape loss
        # Scaling by data-driven nmm_std / nmm_dyn_std puts brow raise/furrow on par with standardized part losses.
        nmm_tgt = self._extract_facial_nmm_torch(target_parts["face"])
        nmm_rec = self._extract_facial_nmm_torch(recon_parts["face"])
        nmm_w = torch.tensor([3.0, 2.5, 1.0, 1.5, 1.0], device=nmm_tgt.device, dtype=torch.float32)
        dyn_w = torch.tensor([4.0, 3.0, 1.0, 1.5, 1.5], device=nmm_tgt.device, dtype=torch.float32)

        nmm_err = ((nmm_rec - nmm_tgt).abs() / self.nmm_std) * nmm_w
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
            tgt_mean = (nmm_tgt * m).sum(dim=1, keepdim=True) / denom
            rec_mean = (nmm_rec * m).sum(dim=1, keepdim=True) / denom
            dyn_err = (((nmm_rec - rec_mean) - (nmm_tgt - tgt_mean)).abs() / self.nmm_dyn_std) * dyn_w
            nmm_loss = (nmm_err * m).sum() / (m.sum() * nmm_w.sum()).clamp_min(1.0)
            nmm_dyn_loss = (dyn_err * m).sum() / (m.sum() * dyn_w.sum()).clamp_min(1.0)
        else:
            tgt_mean = nmm_tgt.mean(dim=1, keepdim=True)
            rec_mean = nmm_rec.mean(dim=1, keepdim=True)
            dyn_err = (((nmm_rec - rec_mean) - (nmm_tgt - tgt_mean)).abs() / self.nmm_dyn_std) * dyn_w
            nmm_loss = nmm_err.sum(dim=-1).mean() / nmm_w.sum()
            nmm_dyn_loss = dyn_err.sum(dim=-1).mean() / dyn_w.sum()

        total = total + (0.4 * nmm_weight) * nmm_loss + (0.6 * nmm_weight) * nmm_dyn_loss
        logs["face_nmm_l1"] = float(nmm_loss.detach().cpu())
        logs["face_nmm_dyn_l1"] = float(nmm_dyn_loss.detach().cpu())

        # Optional direct Stokoe handshape geometry supervision (palm-normalized fingers + bone dirs + pinch + palm normal)
        if hand_geom_weight > 0.0:
            hg_losses = []
            for hname, hsign in (("lhand", -1.0), ("rhand", 1.0)):
                ht = self._extract_hand_stokoe_torch(target_parts[hname], hsign)
                hr = self._extract_hand_stokoe_torch(recon_parts[hname], hsign)
                # Emphasize bone unit vectors (40:70) and pinch/palm scalars (70:78) for crisp minimal pairs
                hw = torch.ones((78,), device=ht.device, dtype=ht.dtype)
                hw[40:70] = 2.0
                hw[70:78] = 3.0
                herr = (hr - ht).abs() * hw
                if mask is not None:
                    m = mask.unsqueeze(-1).float()
                    # Weight frames where hand is actually active/non-collapsed (palm > 0.05 sw)
                    t_palm = torch.linalg.norm(
                        target_parts[hname].view(*target_parts[hname].shape[:-1], 20, 2)[..., 8, :], dim=-1, keepdim=True
                    )
                    hm = m * (t_palm > 0.05).float()
                    hl = (herr * hm).sum() / (hm.sum() * hw.sum()).clamp_min(1.0)
                else:
                    hl = herr.sum(dim=-1).mean() / hw.sum()
                hg_losses.append(hl)
                logs[f"{hname}_stokoe_l1"] = float(hl.detach().cpu())
            total = total + hand_geom_weight * 0.5 * (hg_losses[0] + hg_losses[1])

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

    def _part_l0(self, part: str) -> int | None:
        if self.config.encoding_mode == "axis_aligned":
            return self.config.levels_for(part)[0]
        return None

    def codes_to_step_tokens(self, codes: dict[str, np.ndarray]) -> list[str]:
        """Serialize 6-part discrete codes into a list of 11-char Tekken-aligned ASCII step tokens."""
        t_steps = len(codes["torso"])
        l0_la = self._part_l0("larm")
        l0_ra = self._part_l0("rarm")
        l0_lh = self._part_l0("lhand")
        l0_rh = self._part_l0("rhand")
        l0_fc = self._part_l0("face")
        return [
            _LETTERS[int(codes["torso"][t])]
            + _encode_dl(int(codes["larm"][t]), l0=l0_la)
            + _encode_dl(int(codes["rarm"][t]), l0=l0_ra)
            + _encode_dl(int(codes["lhand"][t]), l0=l0_lh)
            + _encode_dl(int(codes["rhand"][t]), l0=l0_rh)
            + _encode_dl(int(codes["face"][t]), l0=l0_fc)
            for t in range(t_steps)
        ]

    def codes_to_text(self, codes: dict[str, np.ndarray]) -> str:
        """Serialize 6-part discrete codes to compact Tekken-aligned ASCII (11 tokens/step = 55 tok/s @ 5Hz).

        Format: ``<motion> <T><LA><RA><LH><RH><F> ... </motion>``
        """
        return "<motion> " + " ".join(self.codes_to_step_tokens(codes)) + " </motion>"

    def _parse_step_segments(self, raw_segments: list[str]) -> tuple[dict[str, np.ndarray], int, int]:
        l0_la = self._part_l0("larm")
        l0_ra = self._part_l0("rarm")
        l0_lh = self._part_l0("lhand")
        l0_rh = self._part_l0("rhand")
        l0_fc = self._part_l0("face")
        parsed: dict[str, list[int]] = {name: [] for name in PART_NAMES}
        valid_tuples = 0
        in_range_tuples = 0
        for seg in raw_segments:
            tm = _STEP_TOKEN_RE.match(seg)
            if tm is None:
                continue
            valid_tuples += 1
            vals = [
                _LETTER_TO_INT[tm.group(1)],
                _decode_dl(tm.group(2), tm.group(3), l0=l0_la),
                _decode_dl(tm.group(4), tm.group(5), l0=l0_ra),
                _decode_dl(tm.group(6), tm.group(7), l0=l0_lh),
                _decode_dl(tm.group(8), tm.group(9), l0=l0_rh),
                _decode_dl(tm.group(10), tm.group(11), l0=l0_fc),
            ]
            ok_range = all(0 <= vals[i] < self.config.codebook_size(PART_NAMES[i]) for i in range(len(PART_NAMES)))
            if ok_range:
                in_range_tuples += 1
            for i, name in enumerate(PART_NAMES):
                cap = self.config.codebook_size(name) - 1
                parsed[name].append(max(0, min(cap, vals[i])))
        codes = {name: np.asarray(parsed[name], dtype=np.int32) for name in PART_NAMES}
        return codes, valid_tuples, in_range_tuples

    def text_to_codes(self, text: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Parse compact Tekken-aligned motion string (or sign-interleaved blocks) back to per-part codes."""
        m = _MOTION_TAG_RE.search(text or "")
        has_tags = m is not None
        if has_tags:
            inner = m.group(1)
        else:
            # Also support sign-interleaved `<sign ...> tokens </sign>` blocks transparently
            sign_blocks = _SIGN_BLOCK_RE.findall(text or "")
            if sign_blocks:
                has_tags = True
                inner = " ".join(body for _, body in sign_blocks)
            else:
                inner = text or ""

        raw_segments = [seg.strip() for seg in inner.split() if seg.strip()]
        codes, valid_tuples, in_range_tuples = self._parse_step_segments(raw_segments)
        n_raw = max(len(raw_segments), 1)
        stats = {
            "has_tags": 1.0 if has_tags else 0.0,
            "num_steps": float(valid_tuples),
            "valid_tuple_frac": float(valid_tuples / n_raw),
            "in_range_frac": float(in_range_tuples / max(valid_tuples, 1)) if valid_tuples else 0.0,
        }
        return codes, stats

    def parse_interleaved_signs(self, text: str) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, float]]:
        """Parse Sign-Interleaved `<sign gloss="..." plan="..."> [tokens] </sign>` blocks with exact step spans."""
        blocks = _SIGN_BLOCK_RE.findall(text or "")
        all_parts: dict[str, list[np.ndarray]] = {name: [] for name in PART_NAMES}
        sign_entries: list[dict[str, Any]] = []
        cursor = 0
        total_raw = 0
        total_valid = 0
        total_in_range = 0

        for attr_str, body in blocks:
            attrs = dict(_SIGN_ATTR_RE.findall(attr_str))
            segs = [s.strip() for s in body.split() if s.strip()]
            total_raw += len(segs)
            codes, v_cnt, ir_cnt = self._parse_step_segments(segs)
            total_valid += v_cnt
            total_in_range += ir_cnt
            start_s = cursor
            cursor += v_cnt
            if v_cnt > 0:
                for name in PART_NAMES:
                    all_parts[name].append(codes[name])
            sign_entries.append(
                {
                    "gloss": (attrs.get("gloss") or "").strip().upper(),
                    "plan": (attrs.get("plan") or "").strip(),
                    "space": (attrs.get("space") or "neutral").strip().lower(),
                    "nmm": (attrs.get("nmm") or "neutral").strip().lower(),
                    "start_step": start_s,
                    "end_step": cursor,
                    "codes": codes,
                }
            )

        merged = {
            name: np.concatenate(all_parts[name], axis=0) if all_parts[name] else np.zeros((0,), dtype=np.int32)
            for name in PART_NAMES
        }
        stats = {
            "has_sign_blocks": 1.0 if bool(sign_entries) else 0.0,
            "num_signs": float(len(sign_entries)),
            "num_steps": float(total_valid),
            "valid_tuple_frac": float(total_valid / max(total_raw, 1)) if total_raw else 0.0,
            "in_range_frac": float(total_in_range / max(total_valid, 1)) if total_valid else 0.0,
        }
        return sign_entries, merged, stats


def _pose_pair_metrics(real_clips: list[np.ndarray], recon_clips: list[np.ndarray]) -> dict[str, float]:
    """Core pose accuracy, wrist kinematics, and head-motion diagnostics (identical for FSQ and baselines)."""
    torso_errs, head_errs, body_errs = [], [], []
    lwrist_errs, rwrist_errs = [], []
    lelbow_errs, relbow_errs = [], []
    lhand_loc_errs, rhand_loc_errs, face_loc_errs = [], [], []
    lw_path_real = lw_path_rec = rw_path_real = rw_path_rec = 0.0
    head_path_real = head_path_rec = 0.0
    hs_real_sum = hs_rec_sum = 0.0
    wrist_corrs: list[float] = []
    head_corrs: list[float] = []
    palm_matches: list[float] = []
    brow_corrs: list[float] = []
    yaw_corrs: list[float] = []
    roll_corrs: list[float] = []

    torso_idx = list(TORSO_BODY_INDICES)
    head_idx = list(HEAD_BODY_INDICES)

    for real, rec in zip(real_clips, recon_clips, strict=True):
        t_len = min(len(real), len(rec))
        r = real[:t_len]
        p = rec[:t_len]

        body_errs.append(float(np.linalg.norm(p[:, SLICE_BODY] - r[:, SLICE_BODY], axis=-1).mean()))
        torso_errs.append(float(np.linalg.norm(p[:, torso_idx] - r[:, torso_idx], axis=-1).mean()))
        head_errs.append(float(np.linalg.norm(p[:, head_idx] - r[:, head_idx], axis=-1).mean()))
        lelbow_errs.append(float(np.linalg.norm(p[:, IDX_LELBOW] - r[:, IDX_LELBOW], axis=-1).mean()))
        relbow_errs.append(float(np.linalg.norm(p[:, IDX_RELBOW] - r[:, IDX_RELBOW], axis=-1).mean()))
        lwrist_errs.append(float(np.linalg.norm(p[:, IDX_LWRIST] - r[:, IDX_LWRIST], axis=-1).mean()))
        rwrist_errs.append(float(np.linalg.norm(p[:, IDX_RWRIST] - r[:, IDX_RWRIST], axis=-1).mean()))

        if t_len >= 2:
            lw_path_real += float(np.linalg.norm(np.diff(r[:, IDX_LWRIST], axis=0), axis=-1).sum())
            lw_path_rec += float(np.linalg.norm(np.diff(p[:, IDX_LWRIST], axis=0), axis=-1).sum())
            rw_path_real += float(np.linalg.norm(np.diff(r[:, IDX_RWRIST], axis=0), axis=-1).sum())
            rw_path_rec += float(np.linalg.norm(np.diff(p[:, IDX_RWRIST], axis=0), axis=-1).sum())
            head_path_real += float(np.linalg.norm(np.diff(r[:, IDX_NOSE], axis=0), axis=-1).sum())
            head_path_rec += float(np.linalg.norm(np.diff(p[:, IDX_NOSE], axis=0), axis=-1).sum())

        for w_idx in (IDX_LWRIST, IDX_RWRIST):
            for axis in (0, 1):
                if np.std(r[:, w_idx, axis]) > 1e-3 and np.std(p[:, w_idx, axis]) > 1e-3:
                    wrist_corrs.append(float(np.corrcoef(r[:, w_idx, axis], p[:, w_idx, axis])[0, 1]))

        for axis in (0, 1):
            if np.std(r[:, IDX_NOSE, axis]) > 1e-3 and np.std(p[:, IDX_NOSE, axis]) > 1e-3:
                head_corrs.append(float(np.corrcoef(r[:, IDX_NOSE, axis], p[:, IDX_NOSE, axis])[0, 1]))

        # Wrist-centered local handshape MPJPE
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

        # Facial NMM & head pose correlations (brow_raise, head_yaw, head_roll) + headshake energy
        nmm_r = extract_facial_nmm(r[:, SLICE_FACE])
        nmm_p = extract_facial_nmm(p[:, SLICE_FACE])
        for key, bucket in (("brow_raise", brow_corrs), ("head_yaw", yaw_corrs), ("head_roll", roll_corrs)):
            if np.std(nmm_r[key]) > 1e-4 and np.std(nmm_p[key]) > 1e-4:
                bucket.append(float(np.corrcoef(nmm_r[key], nmm_p[key])[0, 1]))
        hs_r = _headshake_score(nmm_r["head_yaw"])
        if hs_r >= 0.15:
            hs_real_sum += hs_r
            hs_rec_sum += _headshake_score(nmm_p["head_yaw"])

    lw_err = float(np.mean(lwrist_errs))
    rw_err = float(np.mean(rwrist_errs))
    lw_pr = float(lw_path_rec / max(lw_path_real, 1e-6))
    rw_pr = float(rw_path_rec / max(rw_path_real, 1e-6))
    head_pr = float(head_path_rec / max(head_path_real, 1e-6))
    hs_ratio = float(hs_rec_sum / hs_real_sum) if hs_real_sum > 1e-6 else 0.0
    return {
        "body_mpjpe": float(np.mean(body_errs)),
        "torso_mpjpe": float(np.mean(torso_errs)),
        "head_mpjpe": float(np.mean(head_errs)),
        "head_path_ratio": head_pr,
        "head_traj_corr": float(np.mean(head_corrs)) if head_corrs else 0.0,
        "lelbow_mpjpe": float(np.mean(lelbow_errs)),
        "relbow_mpjpe": float(np.mean(relbow_errs)),
        "lwrist_mpjpe": lw_err,
        "rwrist_mpjpe": rw_err,
        "wrist_mpjpe": 0.5 * (lw_err + rw_err),
        "lwrist_path_ratio": lw_pr,
        "rwrist_path_ratio": rw_pr,
        "wrist_path_ratio": 0.5 * (lw_pr + rw_pr),
        "wrist_traj_corr": float(np.mean(wrist_corrs)) if wrist_corrs else 0.0,
        "lhand_local_mpjpe": float(np.mean(lhand_loc_errs)),
        "rhand_local_mpjpe": float(np.mean(rhand_loc_errs)),
        "face_local_mpjpe": float(np.mean(face_loc_errs)),
        "palm_facing_acc": float(np.mean(palm_matches)),
        "nmm_head_yaw_corr": float(np.mean(yaw_corrs)) if yaw_corrs else 0.0,
        "nmm_head_roll_corr": float(np.mean(roll_corrs)) if roll_corrs else 0.0,
        "nmm_brow_raise_corr": float(np.mean(brow_corrs)) if brow_corrs else 0.0,
        "headshake_energy_ratio": hs_ratio,
    }


def evaluate_roundtrip_metrics(
    real_clips: list[np.ndarray],
    recon_clips: list[np.ndarray],
    code_records: list[dict[str, np.ndarray]],
    config: FSQConfig,
) -> dict[str, float]:
    """Ceiling Test B metrics: explicit wrist trajectory + per-part MPJPE + palm + NMM + codebook usage."""
    metrics = _pose_pair_metrics(real_clips, recon_clips)
    used_codes: dict[str, set[int]] = {name: set() for name in PART_NAMES}
    for codes in code_records:
        for name in PART_NAMES:
            used_codes[name].update(int(x) for x in codes[name])
    for name in PART_NAMES:
        metrics[f"{name}_codebook_util"] = float(len(used_codes[name]) / config.codebook_size(name))
    return metrics


def _subsample_interp(clip: np.ndarray, stride: int) -> np.ndarray:
    t_len = len(clip)
    idx = np.arange(0, t_len, stride)
    if idx[-1] != t_len - 1:
        idx = np.append(idx, t_len - 1)
    t_grid = np.arange(t_len, dtype=np.float32)
    out = np.empty_like(clip, dtype=np.float32)
    for j in range(clip.shape[1]):
        for d in range(2):
            out[:, j, d] = np.interp(t_grid, idx, clip[idx, j, d])
    return out


def compute_trivial_baselines(real_clips: list[np.ndarray], *, stride: int = 3) -> dict[str, Any]:
    """Compute reference baselines so Ceiling Test B metrics can actually fail if the tokenizer degenerates."""
    per_clip_static = [np.repeat(c.mean(axis=0, keepdims=True), len(c), axis=0) for c in real_clips]
    global_mean = np.concatenate(real_clips, axis=0).mean(axis=0, keepdims=True)
    global_static = [np.repeat(global_mean, len(c), axis=0) for c in real_clips]
    stride_interp = [_subsample_interp(c, stride) for c in real_clips]

    all_pf = np.concatenate([compute_palm_facing(c[:, SLICE_LHAND], c[:, SLICE_RHAND]).ravel() for c in real_clips])
    majority_palm = float(max((all_pf >= 0).mean(), (all_pf < 0).mean()))

    return {
        "per_clip_static": _pose_pair_metrics(real_clips, per_clip_static),
        "global_static": _pose_pair_metrics(real_clips, global_static),
        "keep_every_3rd_frame": _pose_pair_metrics(real_clips, stride_interp),
        "stride_interp_oracle": _pose_pair_metrics(real_clips, stride_interp),
        "majority_palm_acc": majority_palm,
    }


def check_ceiling_b_gates(metrics: dict[str, float], baselines: dict[str, Any]) -> dict[str, Any]:
    """Frozen pre-registered Gate-0 Ceiling Test B pass/fail criteria relative to trivial baselines."""
    static_wrist = float(baselines["per_clip_static"]["wrist_mpjpe"])
    static_head = float(baselines["per_clip_static"]["head_mpjpe"])
    maj_palm = float(baselines["majority_palm_acc"])
    hand_avg = 0.5 * (metrics["lhand_local_mpjpe"] + metrics["rhand_local_mpjpe"])
    min_util = min(metrics[f"{name}_codebook_util"] for name in PART_NAMES)

    wrist_thresh = min(0.065, 0.35 * static_wrist)
    head_thresh = min(0.030, 0.65 * static_head)
    palm_thresh = max(0.92, maj_palm + 0.12)

    checks = {
        "wrist_mpjpe": {
            "value": round(float(metrics["wrist_mpjpe"]), 5),
            "rule": f"<= {wrist_thresh:.4f} (min(0.065, 35% of static {static_wrist:.4f}))",
            "pass": bool(metrics["wrist_mpjpe"] <= wrist_thresh),
        },
        "wrist_path_ratio": {
            "value": round(float(metrics["wrist_path_ratio"]), 5),
            "rule": "in [0.85, 1.15]",
            "pass": bool(0.85 <= metrics["wrist_path_ratio"] <= 1.15),
        },
        "wrist_traj_corr": {
            "value": round(float(metrics["wrist_traj_corr"]), 5),
            "rule": ">= 0.90",
            "pass": bool(metrics["wrist_traj_corr"] >= 0.90),
        },
        "head_mpjpe": {
            "value": round(float(metrics["head_mpjpe"]), 5),
            "rule": f"<= {head_thresh:.4f} (min(0.030, 65% of static {static_head:.4f}))",
            "pass": bool(metrics["head_mpjpe"] <= head_thresh),
        },
        "head_path_ratio": {
            "value": round(float(metrics["head_path_ratio"]), 5),
            "rule": "in [0.75, 1.25]",
            "pass": bool(0.75 <= metrics["head_path_ratio"] <= 1.25),
        },
        "head_traj_corr": {
            "value": round(float(metrics["head_traj_corr"]), 5),
            "rule": ">= 0.80",
            "pass": bool(metrics["head_traj_corr"] >= 0.80),
        },
        "hand_local_mpjpe": {
            "value": round(float(hand_avg), 5),
            "rule": "<= 0.0450",
            "pass": bool(hand_avg <= 0.045),
        },
        "palm_facing_acc": {
            "value": round(float(metrics["palm_facing_acc"]), 5),
            "rule": f">= {palm_thresh:.3f} (max(0.92, maj {maj_palm:.3f} + 0.12))",
            "pass": bool(metrics["palm_facing_acc"] >= palm_thresh),
        },
        "face_local_mpjpe": {
            "value": round(float(metrics["face_local_mpjpe"]), 5),
            "rule": "<= 0.0120",
            "pass": bool(metrics["face_local_mpjpe"] <= 0.012),
        },
        "nmm_head_yaw_corr": {
            "value": round(float(metrics["nmm_head_yaw_corr"]), 5),
            "rule": ">= 0.85",
            "pass": bool(metrics["nmm_head_yaw_corr"] >= 0.85),
        },
        "nmm_head_roll_corr": {
            "value": round(float(metrics["nmm_head_roll_corr"]), 5),
            "rule": ">= 0.80",
            "pass": bool(metrics["nmm_head_roll_corr"] >= 0.80),
        },
        "nmm_brow_raise_corr": {
            "value": round(float(metrics["nmm_brow_raise_corr"]), 5),
            "rule": ">= 0.65",
            "pass": bool(metrics["nmm_brow_raise_corr"] >= 0.65),
        },
        "min_codebook_util": {
            "value": round(float(min_util), 5),
            "rule": ">= 0.70",
            "pass": bool(min_util >= 0.70),
        },
    }
    return {
        "threshold_schema_version": "ceiling_b_v3_frozen",
        "all_numeric_gates_passed": all(c["pass"] for c in checks.values()),
        "passed_count": sum(1 for c in checks.values() if c["pass"]),
        "total_gates": len(checks),
        "human_visual_check_status": "PENDING (must inspect ceiling_b_real.json vs ceiling_b_fsq.json in viewer/index.html)",
        "checks": checks,
    }


GATE_TABLE_METRICS = (
    "lwrist_mpjpe",
    "rwrist_mpjpe",
    "wrist_mpjpe",
    "wrist_path_ratio",
    "wrist_traj_corr",
    "head_mpjpe",
    "head_path_ratio",
    "head_traj_corr",
    "torso_mpjpe",
    "body_mpjpe",
    "lhand_local_mpjpe",
    "rhand_local_mpjpe",
    "face_local_mpjpe",
    "palm_facing_acc",
    "nmm_head_yaw_corr",
    "nmm_head_roll_corr",
    "nmm_brow_raise_corr",
    "headshake_energy_ratio",
)


def build_gate_table_payload(
    *,
    metrics: dict[str, float],
    baselines: dict[str, Any],
    gates: dict[str, Any],
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build the canonical ``ceiling_b_gate_table.json`` payload used to judge Ceiling Test B."""
    st = baselines["per_clip_static"]
    gl = baselines["global_static"]
    k3 = baselines.get("keep_every_3rd_frame", baselines["stride_interp_oracle"])
    maj_palm = float(baselines["majority_palm_acc"])

    rows: list[dict[str, Any]] = []
    for key in GATE_TABLE_METRICS:
        row: dict[str, Any] = {
            "metric": key,
            "fsq": round(float(metrics[key]), 5),
            "per_clip_static": round(float(st[key]), 5),
            "global_static": round(float(gl[key]), 5),
            "keep_every_3rd_frame": round(float(k3[key]), 5),
        }
        if key == "palm_facing_acc":
            row["majority_class"] = round(maj_palm, 5)
        rows.append(row)

    return {
        "schema": "asl_puppet.ceiling_b_gate_table.v1",
        "run_meta": run_meta,
        "comparison_table": rows,
        "codebook_utilization": {name: round(float(metrics[f"{name}_codebook_util"]), 5) for name in PART_NAMES},
        "gates": gates,
    }
