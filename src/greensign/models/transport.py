"""Transport-based classifiers (Phase 3), both ending in a nearest-subspace rule.

* SCDT-NS: signed cumulative distribution transform of each channel over time.
* LOT-NS:  linear optimal transport of each clip, seen as a set of body poses
           (one point per frame, plus a weighted time coordinate), against a
           reference pose set; the displacement field is the embedding.

SCDT details:

SCDT-NS follows PyTransKit's `SCDT_NS` (Rubaiyat et al., TPAMI 2024) and extends
it to many channels in the standard way: each landmark coordinate over time is a
1D signal; its SCDT is computed per channel and the results are concatenated.
Each class is then modelled as a linear subspace of SCDT space, and a clip is
labelled by its nearest class subspace.

Training needs no gradient descent: one transform per clip and one SVD per class.

`scdt_batch` is a vectorised re-implementation of PyTransKit's per-signal loop;
tests check it matches PyTransKit's output exactly. Using it keeps the energy
comparison about the method, not about a slow reference implementation.
"""
from __future__ import annotations

import numpy as np

from .base import SignClassifier, register


def _cdt_part(part: np.ndarray, ref_cdf: np.ndarray, x: np.ndarray) -> np.ndarray:
    """PyTransKit SCDT.transform on rows of `part` (n, N) >= 0; zero rows give zeros.

    Matches gen_inverse(f=CDF, dom_f=x, dom_gf=ref_cdf): for each reference level,
    the first x where the signal's CDF exceeds it (inf if none).
    """
    n, N = part.shape
    mass = part.sum(axis=1)
    out = np.zeros((n, N))
    ok = mass > 0
    if ok.any():
        cdf = np.cumsum(part[ok] / mass[ok, None], axis=1)
        idx = _searchsorted_rows(cdf, ref_cdf)
        vals = np.where(idx < N, x[np.minimum(idx, N - 1)], np.inf)
        out[ok] = vals
    return out


def _searchsorted_rows(cdf: np.ndarray, levels: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Row-wise searchsorted(cdf[i], levels, side='right') for monotone rows, vectorised.

    Counts entries <= each level (valid because every row is non-decreasing),
    in chunks so memory stays at chunk * N * N bytes.
    """
    out = np.empty((cdf.shape[0], levels.shape[0]), dtype=np.int64)
    for i in range(0, cdf.shape[0], chunk):
        out[i:i + chunk] = (cdf[i:i + chunk, :, None] <= levels[None, None, :]).sum(axis=1)
    return out


def scdt_batch(signals: np.ndarray, rm_edge: bool = False, include_mass: bool = False) -> np.ndarray:
    """SCDT features of many 1D signals at once.

    signals: (n, N) on the domain linspace(0, 1, N), uniform reference.
    Returns (n, 2(N-1)) like PyTransKit's SCDT_NS.calc_scdt (positive part's CDT,
    then negative part's, last point dropped), or (n, 2(N-3)) with rm_edge.
    include_mass appends the two part masses (PyTransKit's classifier drops them).
    """
    s = np.asarray(signals, dtype=np.float64)
    N = s.shape[1]
    x = np.linspace(0.0, 1.0, N)
    ref_cdf = np.cumsum(np.full(N, 1.0 / N))
    pos, neg = (np.abs(s) + s) / 2, (np.abs(s) - s) / 2
    p, q = _cdt_part(pos, ref_cdf, x), _cdt_part(neg, ref_cdf, x)
    if rm_edge:
        feats = [p[:, 1:-2], q[:, 1:-2]]
    else:
        feats = [p[:, :-1], q[:, :-1]]
    if include_mass:
        feats += [pos.sum(1, keepdims=True), neg.sum(1, keepdims=True)]
    return np.concatenate(feats, axis=1)


def clip_features(x: np.ndarray, **kw) -> np.ndarray:
    """(n, T, C) clips -> (n, C * F) by SCDT of every channel over time."""
    n, T, C = x.shape
    per_channel = scdt_batch(x.transpose(0, 2, 1).reshape(n * C, T), **kw)
    return per_channel.reshape(n, -1).astype(np.float32)


class _NearestSubspace(SignClassifier):
    """Class subspaces from SVD of each class's embeddings; the subspace size is the
    largest, over classes, number of components reaching `energy` of the cumulative
    singular values (PyTransKit's rule), optionally capped at `max_dim`."""

    energy: float = 0.99
    max_dim: int | None = None
    deform_model: bool = False

    def _features(self, x):
        raise NotImplementedError

    def _fit_subspaces(self, f, y):
        self.classes_ = np.unique(y)
        self.bases, self.dim_ = [], 1
        for c in self.classes_:
            data = f[y == c].astype(np.float64)
            if self.deform_model:                       # translation deformation, as in PyTransKit
                data = np.vstack([data, np.ones((1, data.shape[1]))])
            _, s, vh = np.linalg.svd(data, full_matrices=False)
            cum = np.cumsum(s) / s.sum()
            k = int(np.searchsorted(cum, self.energy) + 1)
            self.dim_ = max(self.dim_, k)
            self.bases.append(vh)
        if self.max_dim:
            self.dim_ = min(self.dim_, self.max_dim)
        self.bases = [b[: self.dim_].astype(np.float32) for b in self.bases]
        return self

    def fit(self, x, y, groups=None):
        return self._fit_subspaces(self._features(x), y)

    def decision_distances(self, x) -> np.ndarray:
        f = self._features(x)
        return np.stack([np.linalg.norm(f - (f @ b.T) @ b, axis=1) for b in self.bases], axis=1)

    def predict(self, x):
        return self.classes_[self.decision_distances(x).argmin(axis=1)]

    def n_parameters(self):
        return int(sum(b.size for b in self.bases)) + int(getattr(self, "reference_", np.zeros(0)).size)

    def size_bytes(self):
        return int(sum(b.nbytes for b in self.bases)) + int(getattr(self, "reference_", np.zeros(0)).nbytes)


@register
class SCDTNearestSubspace(_NearestSubspace):
    """SCDT-NS. `energy` picks the subspace size as in PyTransKit (0.99 of the
    cumulative singular values; the largest size over classes is used for all)."""
    name = "scdt_ns"

    def __init__(self, seed: int = 0, energy: float = 0.99, max_dim: int | None = None,
                 rm_edge: bool = False, include_mass: bool = False, deform_model: bool = False):
        self.seed, self.energy, self.max_dim = seed, energy, max_dim
        self.rm_edge, self.include_mass, self.deform_model = rm_edge, include_mass, deform_model
        self.bases: list[np.ndarray] = []

    def _features(self, x):
        return clip_features(x, rm_edge=self.rm_edge, include_mass=self.include_mass)


def lot_points(x: np.ndarray, time_weight: float) -> np.ndarray:
    """(n, T, C) clips -> (n, T, C + 1) point sets: each frame's pose plus its scaled time."""
    n, T, _ = x.shape
    t = np.broadcast_to(np.linspace(0.0, 1.0, T)[None, :, None] * time_weight, (n, T, 1))
    return np.concatenate([x, t], axis=2)


def lot_embed(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Exact LOT displacement embedding for equal-size, uniformly weighted point sets.

    With uniform weights and equal counts the optimal plan is an assignment
    (Hungarian). Matches PyTransKit LinearOptimalTransport(solver="hungarian",
    representation="displacement"), flattened in the same (Fortran) order.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    n, T, D = points.shape
    w = np.sqrt(1.0 / T)
    out = np.empty((n, T * D), dtype=np.float32)
    for i in range(n):
        cost = cdist(points[i], reference, metric="sqeuclidean")
        row, col = linear_sum_assignment(cost)
        moved = np.empty_like(reference)
        moved[col] = points[i][row]
        out[i] = ((moved - reference) * w).reshape(-1, order="F")
    return out


@register
class LOTNearestSubspace(_NearestSubspace):
    """LOT-NS. The reference is a k-means summary of all training poses (k = frames
    per clip), so it is computed from training data only and counted in training cost."""
    name = "lot_ns"

    def __init__(self, seed: int = 0, time_weight: float = 1.0, energy: float = 0.99,
                 max_dim: int | None = None, deform_model: bool = False, kmeans_sample: int = 50000):
        self.seed, self.time_weight, self.energy, self.max_dim = seed, time_weight, energy, max_dim
        self.deform_model, self.kmeans_sample = deform_model, kmeans_sample
        self.bases: list[np.ndarray] = []

    def _features(self, x):
        return lot_embed(lot_points(x.astype(np.float64), self.time_weight), self.reference_)

    def fit(self, x, y, groups=None):
        from sklearn.cluster import KMeans
        pts = lot_points(x.astype(np.float64), self.time_weight)
        flat = pts.reshape(-1, pts.shape[2])
        rng = np.random.default_rng(self.seed)
        if len(flat) > self.kmeans_sample:
            flat = flat[rng.choice(len(flat), self.kmeans_sample, replace=False)]
        km = KMeans(n_clusters=x.shape[1], n_init=3, random_state=self.seed).fit(flat)
        centres = km.cluster_centers_
        self.reference_ = centres[np.argsort(centres[:, -1])]   # ordered by time, for readability
        return self._fit_subspaces(lot_embed(pts, self.reference_), y)
