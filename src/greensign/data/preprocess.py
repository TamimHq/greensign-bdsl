"""Preprocessing shared by every model, so comparisons differ only in the classifier.

Steps, all deterministic:
  1. Fill missing hand frames (all-zero) by linear interpolation in time;
     hands missing for the whole clip stay zero and are flagged.
  2. Body-centred normalisation: translate to the shoulder midpoint and divide by
     shoulder width, removing signer position and camera distance.
  3. Mirror left-handed clips (meta["hand"] == "L") so every clip is signed with
     the right hand: negate x and swap left/right body parts. Needs step 2.
  4. Resample to a fixed number of frames (linear interpolation), removing
     signing speed differences.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import L_SHOULDER, N_POINTS, PART_POINTS, POSE_MIRROR_PAIRS, R_SHOULDER, Sample

_EPS = 1e-6


@dataclass(frozen=True)
class PreprocessConfig:
    n_frames: int = 32
    normalize: bool = True
    interpolate_missing: bool = True
    mirror_left: bool = True


def _as_points(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], N_POINTS, 3)


def _interp_missing(points: np.ndarray, part: range) -> tuple[np.ndarray, float]:
    """Interpolate frames where a hand is all zeros. Returns points and missing fraction."""
    idx = list(part)
    present = np.abs(points[:, idx, :]).sum(axis=(1, 2)) > _EPS
    frac_missing = 1.0 - present.mean()
    if present.all() or not present.any():
        return points, float(frac_missing)
    t = np.arange(points.shape[0])
    good = t[present]
    for j in idx:
        for c in range(3):
            points[:, j, c] = np.interp(t, good, points[good, j, c])
    return points, float(frac_missing)


def _normalize(points: np.ndarray) -> np.ndarray:
    ls, rs = points[:, L_SHOULDER, :], points[:, R_SHOULDER, :]
    centre = ((ls + rs) / 2.0).mean(axis=0)                       # one centre per clip
    width = np.linalg.norm((ls - rs)[:, :2], axis=1).mean()
    if not np.isfinite(width) or width < _EPS:
        width = 1.0
    out = (points - centre) / width
    # Keep genuinely missing hands at exactly zero so models can tell them apart.
    for part in ("left", "right"):
        idx = list(PART_POINTS[part])
        absent = np.abs(points[:, idx, :]).sum(axis=(1, 2)) <= _EPS
        out[np.ix_(absent, idx, range(3))] = 0.0
    return out


_MIRROR_INDEX = np.arange(N_POINTS)
for _a, _b in POSE_MIRROR_PAIRS:
    _MIRROR_INDEX[_a], _MIRROR_INDEX[_b] = _b, _a
for _l, _r in zip(PART_POINTS["left"], PART_POINTS["right"]):
    _MIRROR_INDEX[_l], _MIRROR_INDEX[_r] = _r, _l


def mirror(points: np.ndarray) -> np.ndarray:
    """Left-right mirror of body-centred points (T, 75, 3); mirroring twice is the identity."""
    out = points[:, _MIRROR_INDEX, :].copy()
    out[..., 0] *= -1.0
    return out


def resample(x: np.ndarray, n_frames: int) -> np.ndarray:
    T = x.shape[0]
    if T == n_frames:
        return x.astype(np.float32, copy=True)
    src = np.linspace(0.0, T - 1, n_frames)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None]
    return ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)


def preprocess_sample(s: Sample, cfg: PreprocessConfig) -> tuple[np.ndarray, dict]:
    points = _as_points(s.x.astype(np.float64)).copy()
    info = {}
    if cfg.interpolate_missing:
        for part in ("left", "right"):
            points, frac = _interp_missing(points, PART_POINTS[part])
            info[f"{part}_missing_frac"] = frac
    if cfg.normalize:
        points = _normalize(points)
    info["mirrored"] = bool(cfg.mirror_left and s.meta.get("hand") == "L")
    if info["mirrored"]:
        if not cfg.normalize:
            raise ValueError("mirroring needs body-centred coordinates (normalize=True)")
        points = mirror(points)
    x = points.reshape(points.shape[0], -1)
    return resample(x, cfg.n_frames), info


def preprocess(samples: list[Sample], cfg: PreprocessConfig) -> tuple[np.ndarray, list[dict]]:
    """Return a dense (N, n_frames, 225) array and per-sample preprocessing info."""
    xs, infos = zip(*(preprocess_sample(s, cfg) for s in samples)) if samples else ((), ())
    if not xs:
        return np.zeros((0, cfg.n_frames, N_POINTS * 3), np.float32), []
    return np.stack(xs).astype(np.float32), list(infos)
