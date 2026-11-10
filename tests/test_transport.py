import numpy as np
import pytest

import greensign.models  # noqa: F401
from greensign.data.preprocess import PreprocessConfig, preprocess
from greensign.data.splits import random_split
from greensign.data.synthetic import make_dataset
from greensign.models.base import build
from greensign.models.transport import _searchsorted_rows, clip_features, scdt_batch

pt = pytest.importorskip("pytranskit")
from pytranskit.classification.scdt_ns import SCDT_NS  # noqa: E402


def _signals(rng, n=40, N=24):
    s = rng.normal(0, 1, (n, N))
    s[0] = 0.0                      # empty signal
    s[1] = np.abs(s[1])             # positive only
    s[2] = -np.abs(s[2])            # negative only
    s[3, :] = 0.0
    s[3, 5] = 2.0                   # single spike
    return s


@pytest.mark.parametrize("rm_edge", [False, True])
def test_scdt_matches_pytranskit_exactly(rm_edge):
    s = _signals(np.random.default_rng(0))
    N = s.shape[1]
    ref = SCDT_NS(num_classes=1, rm_edge=rm_edge)
    t0 = np.linspace(0, 1, N)
    s0 = np.ones(N) / N
    expected = np.stack([ref.calc_scdt(row, t0, s0, t0) for row in s])
    np.testing.assert_allclose(scdt_batch(s, rm_edge=rm_edge), expected, rtol=0, atol=1e-12)


def test_vectorised_searchsorted_matches_numpy():
    rng = np.random.default_rng(1)
    cdf = np.cumsum(rng.random((70, 16)), axis=1)
    cdf /= cdf[:, -1:]
    levels = np.cumsum(np.full(16, 1 / 16))
    expected = np.stack([np.searchsorted(c, levels, side="right") for c in cdf])
    np.testing.assert_array_equal(_searchsorted_rows(cdf, levels), expected)


def test_single_channel_classifier_matches_pytranskit():
    rng = np.random.default_rng(2)
    N, n_per = 32, 15
    t = np.linspace(0, 1, N)
    X, y = [], []
    for c, centre in enumerate([0.3, 0.5, 0.7]):        # bumps at different times, jittered
        for _ in range(n_per):
            mu = centre + rng.normal(0, 0.03)
            X.append(np.exp(-((t - mu) ** 2) / 0.005) - 0.3 * np.exp(-((t - mu - 0.15) ** 2) / 0.005))
            y.append(c)
    X, y = np.array(X), np.array(y)
    tr, te = np.arange(len(y)) % 3 != 0, np.arange(len(y)) % 3 == 0
    ref = SCDT_NS(num_classes=3)
    ref.fit(X[tr], y[tr])
    ours = build("scdt_ns").fit(X[tr][:, :, None], y[tr])       # one channel
    np.testing.assert_array_equal(ours.predict(X[te][:, :, None]), ref.predict(X[te]))
    assert (ours.predict(X[te][:, :, None]) == y[te]).mean() == 1.0


def test_clip_features_shape():
    x = np.random.default_rng(3).normal(0, 1, (4, 16, 5))
    f = clip_features(x)
    assert f.shape == (4, 5 * 2 * 15) and f.dtype == np.float32
    np.testing.assert_allclose(f[0, :30], scdt_batch(x[0].T)[0], atol=1e-6)


def test_scdt_ns_learns_synthetic_signs():
    data = make_dataset(n_classes=8, n_signers=5, reps=4, seed=5)
    labels = {c: i for i, c in enumerate(sorted({s.label for s in data}))}
    y = np.array([labels[s.label] for s in data])
    x, _ = preprocess(data, PreprocessConfig(24))
    sp = random_split(data, 0.25, 0)
    m = build("scdt_ns").fit(x[sp.train], y[sp.train])
    assert (m.predict(x[sp.test]) == y[sp.test]).mean() > 0.6
    assert m.n_parameters() > 0 and m.size_bytes() > 0


def test_lot_embedding_matches_pytranskit():
    from pytranskit.optrans.lot.engine import LinearOptimalTransport
    from greensign.models.transport import lot_embed
    rng = np.random.default_rng(6)
    ref = rng.normal(0, 1, (10, 4))
    pts = rng.normal(0, 1, (5, 10, 4))
    lot = LinearOptimalTransport(ref, solver="hungarian", representation="displacement")
    expected = np.stack([lot.transform_sample(p).embedding for p in pts])
    np.testing.assert_allclose(lot_embed(pts, ref), expected, atol=1e-6)


def test_lot_time_weight_controls_order_sensitivity():
    from greensign.models.transport import lot_embed, lot_points
    rng = np.random.default_rng(7)
    clip = rng.normal(0, 1, (1, 12, 3))
    reversed_clip = clip[:, ::-1]
    ref = lot_points(np.zeros((1, 12, 3)), 1.0)[0] + rng.normal(0, 0.1, (12, 4))
    # Without time, a clip and its reversal are the same set of poses: same embedding.
    a0 = lot_embed(lot_points(clip, 0.0), ref)
    b0 = lot_embed(lot_points(reversed_clip, 0.0), ref)
    np.testing.assert_allclose(a0[:, :36], b0[:, :36], atol=1e-6)
    # With a strong time weight, reversal changes the embedding.
    a1 = lot_embed(lot_points(clip, 10.0), ref)
    b1 = lot_embed(lot_points(reversed_clip, 10.0), ref)
    assert np.abs(a1 - b1).max() > 0.1


def test_lot_ns_learns_synthetic_signs():
    data = make_dataset(n_classes=8, n_signers=5, reps=4, seed=5)
    labels = {c: i for i, c in enumerate(sorted({s.label for s in data}))}
    y = np.array([labels[s.label] for s in data])
    x, _ = preprocess(data, PreprocessConfig(16))
    sp = random_split(data, 0.25, 0)
    m = build("lot_ns", time_weight=2.0).fit(x[sp.train], y[sp.train])
    assert (m.predict(x[sp.test]) == y[sp.test]).mean() > 0.6
    assert m.reference_.shape == (16, 226)
