"""Per-part DTW-MPJPE, facial NMM verification, jerk ratios, and paired bootstrap significance.

Every metric breaks out body, wrist-local left hand, wrist-local right hand, and nose-local face
separately so blurred/averaged handshapes can never hide behind aggregate pose distance.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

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

_TORSO_INDICES = (0, 1, 2, 3, 4, 5, 6, 11, 12)
_HEAD_INDICES = (0, 1, 2, 3, 4)


def banded_dtw_path(seq_a: np.ndarray, seq_b: np.ndarray, *, band_ratio: float = 0.25) -> list[tuple[int, int]]:
    """Sakoe-Chiba banded Dynamic Time Warping alignment between [Ta, D] and [Tb, D]."""
    ta, tb = len(seq_a), len(seq_b)
    if ta == 0 or tb == 0:
        return []
    band = max(int(math.ceil(max(ta, tb) * band_ratio)), abs(ta - tb) + 2)

    # Pairwise Euclidean cost matrix [Ta, Tb]
    diff = seq_a[:, None, :] - seq_b[None, :, :]
    cost = np.linalg.norm(diff, axis=-1)

    inf = 1e18
    dp = np.full((ta, tb), inf, dtype=np.float64)
    ptr = np.zeros((ta, tb), dtype=np.int8)  # 0=diag, 1=up(i-1,j), 2=left(i,j-1)
    dp[0, 0] = cost[0, 0]

    for i in range(ta):
        j_center = int(round(i * (tb - 1) / max(ta - 1, 1)))
        j_lo = max(0, j_center - band)
        j_hi = min(tb - 1, j_center + band)
        for j in range(j_lo, j_hi + 1):
            if i == 0 and j == 0:
                continue
            c = cost[i, j]
            best = inf
            best_dir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]
                best_dir = 0
            if i > 0 and dp[i - 1, j] < best:
                best = dp[i - 1, j]
                best_dir = 1
            if j > 0 and dp[i, j - 1] < best:
                best = dp[i, j - 1]
                best_dir = 2
            dp[i, j] = c + best
            ptr[i, j] = best_dir

    path: list[tuple[int, int]] = []
    i, j = ta - 1, tb - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        d = int(ptr[i, j])
        if d == 0:
            i, j = max(0, i - 1), max(0, j - 1)
        elif d == 1:
            i = max(0, i - 1)
        else:
            j = max(0, j - 1)
    path.reverse()
    return path


def _wrist_jerk(xy: np.ndarray, fps: float = 15.0) -> float:
    wrists = xy[:, [IDX_LWRIST, IDX_RWRIST], :]
    if len(wrists) < 4:
        return 0.0
    return float(np.linalg.norm(np.diff(wrists, n=3, axis=0), axis=-1).mean() * (fps**3))


def _headshake_energy(head_yaw: np.ndarray) -> float:
    if len(head_yaw) < 4:
        return 0.0
    centered = head_yaw - float(np.median(head_yaw))
    active = np.abs(centered) > 0.03
    if active.sum() < 3:
        return 0.0
    s = np.sign(centered[active])
    flips = int(np.sum(s[1:] * s[:-1] < 0))
    amp = float(np.percentile(np.abs(centered), 90))
    return float(flips * amp)


def compute_clip_pose_metrics(
    pred_xy: np.ndarray,
    ref_xy: np.ndarray,
    *,
    fps: float = 15.0,
    nmm_hint: str = "neutral",
) -> dict[str, float]:
    """Compare one predicted canonical clip [Tp, 123, 2] against ground truth [Tr, 123, 2]."""
    if len(pred_xy) < 2 or len(ref_xy) < 2:
        return {
            "body_dtw_mpjpe": 2.0,
            "torso_dtw_mpjpe": 2.0,
            "head_dtw_mpjpe": 2.0,
            "head_path_ratio": 0.0,
            "lwrist_dtw_mpjpe": 2.0,
            "rwrist_dtw_mpjpe": 2.0,
            "wrist_dtw_mpjpe": 2.0,
            "wrist_path_ratio": 0.0,
            "lhand_local_dtw_mpjpe": 1.0,
            "rhand_local_dtw_mpjpe": 1.0,
            "face_local_dtw_mpjpe": 1.0,
            "palm_facing_dtw_acc": 0.0,
            "duration_ratio": 0.0,
            "jerk_ratio": 0.0,
            "pred_headshake": 0.0,
            "ref_headshake": 0.0,
            "pred_brow_raise_delta": 0.0,
            "ref_brow_raise_delta": 0.0,
            "pred_brow_furrow_delta": 0.0,
            "ref_brow_furrow_delta": 0.0,
            "nmm_match": 0.0,
        }

    # Align on wrists (3x weighted) + elbows + fingertips so timing warps reflect actual sign paths
    def _align_feat(xy: np.ndarray) -> np.ndarray:
        wrists = (xy[:, [IDX_LWRIST, IDX_RWRIST], :] * 3.0).reshape(len(xy), -1)
        b = xy[:, SLICE_BODY, :].reshape(len(xy), -1)
        lh = (xy[:, SLICE_LHAND][:, [4, 8, 12, 16, 20]] - xy[:, SLICE_LHAND][:, 0:1]).reshape(len(xy), -1)
        rh = (xy[:, SLICE_RHAND][:, [4, 8, 12, 16, 20]] - xy[:, SLICE_RHAND][:, 0:1]).reshape(len(xy), -1)
        return np.concatenate([wrists, b, lh, rh], axis=-1)

    path = banded_dtw_path(_align_feat(pred_xy), _align_feat(ref_xy))
    pi = np.array([p for p, _ in path], dtype=np.int64)
    ri = np.array([r for _, r in path], dtype=np.int64)

    p_al = pred_xy[pi]
    r_al = ref_xy[ri]

    body_err = float(np.linalg.norm(p_al[:, SLICE_BODY] - r_al[:, SLICE_BODY], axis=-1).mean())
    torso_err = float(np.linalg.norm(p_al[:, _TORSO_INDICES] - r_al[:, _TORSO_INDICES], axis=-1).mean())
    head_err = float(np.linalg.norm(p_al[:, _HEAD_INDICES] - r_al[:, _HEAD_INDICES], axis=-1).mean())
    lwrist_err = float(np.linalg.norm(p_al[:, IDX_LWRIST] - r_al[:, IDX_LWRIST], axis=-1).mean())
    rwrist_err = float(np.linalg.norm(p_al[:, IDX_RWRIST] - r_al[:, IDX_RWRIST], axis=-1).mean())
    wrist_err = 0.5 * (lwrist_err + rwrist_err)

    pred_h_path = float(np.linalg.norm(np.diff(pred_xy[:, IDX_NOSE], axis=0), axis=-1).sum())
    ref_h_path = float(np.linalg.norm(np.diff(ref_xy[:, IDX_NOSE], axis=0), axis=-1).sum())
    head_path_ratio = float(pred_h_path / max(ref_h_path, 1e-4))

    pred_w_path = float(
        np.linalg.norm(np.diff(pred_xy[:, IDX_LWRIST], axis=0), axis=-1).sum()
        + np.linalg.norm(np.diff(pred_xy[:, IDX_RWRIST], axis=0), axis=-1).sum()
    )
    ref_w_path = float(
        np.linalg.norm(np.diff(ref_xy[:, IDX_LWRIST], axis=0), axis=-1).sum()
        + np.linalg.norm(np.diff(ref_xy[:, IDX_RWRIST], axis=0), axis=-1).sum()
    )
    wrist_path_ratio = float(pred_w_path / max(ref_w_path, 1e-4))

    p_lh = p_al[:, SLICE_LHAND][:, 1:] - p_al[:, SLICE_LHAND][:, 0:1]
    r_lh = r_al[:, SLICE_LHAND][:, 1:] - r_al[:, SLICE_LHAND][:, 0:1]
    lhand_err = float(np.linalg.norm(p_lh - r_lh, axis=-1).mean())

    p_rh = p_al[:, SLICE_RHAND][:, 1:] - p_al[:, SLICE_RHAND][:, 0:1]
    r_rh = r_al[:, SLICE_RHAND][:, 1:] - r_al[:, SLICE_RHAND][:, 0:1]
    rhand_err = float(np.linalg.norm(p_rh - r_rh, axis=-1).mean())

    p_fc = p_al[:, SLICE_FACE] - p_al[:, SLICE_FACE][:, 30:31]
    r_fc = r_al[:, SLICE_FACE] - r_al[:, SLICE_FACE][:, 30:31]
    face_err = float(np.linalg.norm(p_fc - r_fc, axis=-1).mean())

    pf_p = compute_palm_facing(p_al[:, SLICE_LHAND], p_al[:, SLICE_RHAND])
    pf_r = compute_palm_facing(r_al[:, SLICE_LHAND], r_al[:, SLICE_RHAND])
    palm_acc = float(((pf_p >= 0) == (pf_r >= 0)).mean())

    nmm_p = extract_facial_nmm(pred_xy[:, SLICE_FACE])
    nmm_r = extract_facial_nmm(ref_xy[:, SLICE_FACE])
    pred_hs = _headshake_energy(nmm_p["head_yaw"])
    ref_hs = _headshake_energy(nmm_r["head_yaw"])
    pred_br = float(np.percentile(nmm_p["brow_raise"], 95) - np.percentile(nmm_p["brow_raise"], 10))
    ref_br = float(np.percentile(nmm_r["brow_raise"], 95) - np.percentile(nmm_r["brow_raise"], 10))
    pred_bf = float(np.percentile(nmm_p["brow_furrow"], 95) - np.percentile(nmm_p["brow_furrow"], 10))
    ref_bf = float(np.percentile(nmm_r["brow_furrow"], 95) - np.percentile(nmm_r["brow_furrow"], 10))

    # NMM consistency score: evaluates ALL active linguistic tags independently (supports compound tags like wh-q+neg)
    hint_l = (nmm_hint or "").lower()
    sub_scores: list[float] = []
    if "neg" in hint_l:
        sub_scores.append(float(np.clip(pred_hs / max(ref_hs, 0.12), 0.0, 1.0)))
    if "wh-q" in hint_l:
        # ASL wh-questions are marked by furrowed brows (not raised brows)
        sub_scores.append(float(np.clip(1.0 - abs(pred_bf - ref_bf) / max(ref_bf, 0.12), 0.0, 1.0)))
    if "yn-q" in hint_l or "topic" in hint_l:
        sub_scores.append(float(np.clip(1.0 - abs(pred_br - ref_br) / max(ref_br, 0.12), 0.0, 1.0)))

    if sub_scores:
        nmm_match = float(np.mean(sub_scores))
    else:
        hs_neutral = float(np.clip(1.0 - abs(pred_hs - ref_hs) / 0.35, 0.0, 1.0))
        br_neutral = float(np.clip(1.0 - abs(pred_br - ref_br) / 0.25, 0.0, 1.0))
        nmm_match = 0.5 * (hs_neutral + br_neutral)

    ref_jerk = max(_wrist_jerk(ref_xy, fps), 1e-3)
    pred_jerk = _wrist_jerk(pred_xy, fps)

    return {
        "body_dtw_mpjpe": body_err,
        "torso_dtw_mpjpe": torso_err,
        "head_dtw_mpjpe": head_err,
        "head_path_ratio": head_path_ratio,
        "lwrist_dtw_mpjpe": lwrist_err,
        "rwrist_dtw_mpjpe": rwrist_err,
        "wrist_dtw_mpjpe": wrist_err,
        "wrist_path_ratio": wrist_path_ratio,
        "lhand_local_dtw_mpjpe": lhand_err,
        "rhand_local_dtw_mpjpe": rhand_err,
        "face_local_dtw_mpjpe": face_err,
        "palm_facing_dtw_acc": palm_acc,
        "duration_ratio": float(len(pred_xy) / max(len(ref_xy), 1)),
        "jerk_ratio": float(pred_jerk / ref_jerk),
        "pred_headshake": pred_hs,
        "ref_headshake": ref_hs,
        "pred_brow_raise_delta": pred_br,
        "ref_brow_raise_delta": ref_br,
        "pred_brow_furrow_delta": pred_bf,
        "ref_brow_furrow_delta": ref_bf,
        "nmm_match": nmm_match,
    }


def paired_bootstrap_test(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test checking whether system B beats system A (returns mean diff, 95% CI, p-value)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError(f"Expected equal non-empty arrays, got {a.shape} and {b.shape}")

    diffs = (b - a) if higher_is_better else (a - b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)

    obs = float(diffs.mean())
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # One-sided p-value: fraction of resamples where B is NOT better than A
    p_val = float((boot_means <= 0.0).mean())
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "improvement": obs,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
    }


def aggregate_metrics(per_clip: list[dict[str, float]]) -> dict[str, Any]:
    if not per_clip:
        return {}
    keys = sorted(per_clip[0].keys())
    return {k: round(float(np.mean([row[k] for row in per_clip])), 5) for k in keys}
