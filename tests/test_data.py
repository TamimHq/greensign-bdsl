import numpy as np
import pytest

from greensign.data import io
from greensign.data.preprocess import PreprocessConfig, preprocess, preprocess_sample, resample
from greensign.data.schema import (FEATURE_DIM, HOLISTIC_DIM, LEFT_SLICE, PART_POINTS, POSE_SLICE,
                                   RIGHT_SLICE, DataContractError, Sample, select_pose_hands,
                                   validate_sample)
from greensign.data.splits import (LeakageError, Split, assert_no_leakage, random_split,
                                   signer_split, subsample_train)
from greensign.data.synthetic import make_dataset


@pytest.fixture(scope="module")
def samples():
    return make_dataset(n_classes=6, n_signers=5, reps=3, seed=1)


# ---------- schema ----------
def test_select_pose_hands_takes_correct_columns():
    raw = np.arange(5 * HOLISTIC_DIM, dtype=np.float32).reshape(5, HOLISTIC_DIM)
    out = select_pose_hands(raw)
    assert out.shape == (5, FEATURE_DIM)
    np.testing.assert_array_equal(out[:, :99], raw[:, POSE_SLICE])
    np.testing.assert_array_equal(out[:, 99:162], raw[:, LEFT_SLICE])
    np.testing.assert_array_equal(out[:, 162:], raw[:, RIGHT_SLICE])


@pytest.mark.parametrize("shape", [(10, 100), (10,), (2, 3, 225)])
def test_bad_shapes_rejected(shape):
    with pytest.raises(DataContractError):
        select_pose_hands(np.zeros(shape))


def test_validate_rejects_nan_and_short_clips():
    x = np.zeros((10, FEATURE_DIM), np.float32)
    x[3, 5] = np.nan
    with pytest.raises(DataContractError):
        validate_sample(Sample(x, "W1", "U1", "a"))
    with pytest.raises(DataContractError):
        validate_sample(Sample(np.zeros((2, FEATURE_DIM), np.float32), "W1", "U1", "b"))


# ---------- preprocessing ----------
def test_normalisation_removes_position_and_scale(samples):
    s = samples[0]
    pts = s.x.reshape(s.x.shape[0], -1, 3)
    present = np.abs(pts).sum(axis=2) > 0           # keep missing hands at zero
    moved = np.where(present[..., None], pts * 1.7 + np.array([0.3, -0.2, 0.1]), 0.0)
    s2 = Sample(moved.reshape(s.x.shape).astype(np.float32), s.label, s.signer, "moved")
    cfg = PreprocessConfig(n_frames=16)
    a, _ = preprocess_sample(s, cfg)
    b, _ = preprocess_sample(s2, cfg)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_missing_hand_frames_are_interpolated():
    T = 10
    pts = np.ones((T, 75, 3), np.float32)
    pts[:, 11] = [1, 0, 0]
    pts[:, 12] = [-1, 0, 0]
    right = list(PART_POINTS["right"])
    pts[:, right, 0] = np.arange(T)[:, None]
    pts[4, right] = 0.0                                # dropped frame
    s = Sample(pts.reshape(T, -1), "W1", "U1", "x")
    out, info = preprocess_sample(s, PreprocessConfig(n_frames=T, normalize=False))
    out = out.reshape(T, 75, 3)
    np.testing.assert_allclose(out[4, right, 0], 4.0)
    assert info["right_missing_frac"] == pytest.approx(0.1)


def test_fully_missing_hand_stays_zero_after_normalisation(samples):
    s = samples[0]
    pts = s.x.reshape(s.x.shape[0], 75, 3).copy()
    pts[:, list(PART_POINTS["left"])] = 0.0
    out, info = preprocess_sample(Sample(pts.reshape(s.x.shape), "W1", "U1", "y"), PreprocessConfig())
    assert info["left_missing_frac"] == 1.0
    assert np.all(out.reshape(-1, 75, 3)[:, list(PART_POINTS["left"])] == 0)


def test_resample_keeps_endpoints_and_length():
    x = np.linspace(0, 1, 50)[:, None].repeat(3, axis=1)
    r = resample(x, 7)
    assert r.shape == (7, 3)
    np.testing.assert_allclose(r[[0, -1], 0], [0, 1])


def test_preprocess_is_deterministic(samples):
    a, _ = preprocess(samples, PreprocessConfig())
    b, _ = preprocess(samples, PreprocessConfig())
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.float32 and np.isfinite(a).all()


# ---------- splits ----------
def test_signer_split_has_no_shared_signers(samples):
    for seed in range(5):
        sp = signer_split(samples, None, 2, seed)
        assert_no_leakage(sp, samples)
        assert {samples[i].signer for i in sp.test} == set(sp.test_signers)


def test_leakage_check_catches_overlap(samples):
    sp = signer_split(samples, ["U1"], 1, 0)
    bad = Split(np.append(sp.train, sp.test[0]), sp.test, "signers", sp.test_signers)
    with pytest.raises(LeakageError):
        assert_no_leakage(bad, samples)


def test_leakage_check_catches_duplicate_ids(samples):
    dup = samples + [Sample(samples[0].x, samples[0].label, samples[0].signer, samples[0].sample_id)]
    sp = Split(np.arange(len(samples)), np.array([len(samples)]), "random")
    with pytest.raises(LeakageError):
        assert_no_leakage(sp, dup)


def test_random_split_is_stratified_and_seeded(samples):
    a, b = random_split(samples, 0.2, 3), random_split(samples, 0.2, 3)
    np.testing.assert_array_equal(a.test, b.test)
    assert {samples[i].label for i in a.test} == {s.label for s in samples}


def test_subsample_keeps_every_class(samples):
    sp = subsample_train(random_split(samples, 0.2, 0), samples, 0.1, 0)
    assert {samples[i].label for i in sp.train} == {s.label for s in samples}
    assert_no_leakage(sp, samples)


def test_unknown_test_signer_rejected(samples):
    with pytest.raises(ValueError):
        signer_split(samples, ["U99"], 1, 0)


# ---------- io ----------
def test_npy_tree_roundtrip_and_skips(tmp_path, samples):
    for i, s in enumerate(samples[:4]):
        full = np.zeros((s.x.shape[0], HOLISTIC_DIM), np.float32)
        full[:, POSE_SLICE], full[:, LEFT_SLICE], full[:, RIGHT_SLICE] = s.x[:, :99], s.x[:, 99:162], s.x[:, 162:]
        (tmp_path / s.label).mkdir(exist_ok=True)
        np.save(tmp_path / s.label / f"{s.label}_{s.signer}_{i}.npy", full)
    np.save(tmp_path / "README_junk.npy", np.zeros((5, 5)))
    loaded, skipped = io.load_npy_tree(tmp_path)
    assert len(loaded) == 4 and len(skipped) == 1
    np.testing.assert_array_equal(loaded[0].x, samples[0].x)
    assert loaded[0].label == samples[0].label and loaded[0].signer == samples[0].signer


def test_packed_roundtrip_and_corruption(tmp_path, samples):
    p = tmp_path / "d.npz"
    io.save_packed(samples, p)
    back = io.load_packed(p)
    assert [s.sample_id for s in back] == [s.sample_id for s in samples]
    np.testing.assert_array_equal(back[-1].x, samples[-1].x)
    z = dict(np.load(p))
    z["lengths"] = z["lengths"][:-1]
    np.savez(tmp_path / "bad.npz", **z)
    with pytest.raises(DataContractError):
        io.load_packed(tmp_path / "bad.npz")


def test_recording_split_keeps_recordings_whole():
    from greensign.data.splits import recording_id, recording_split
    data = make_dataset(n_classes=6, n_signers=5, reps=4, seed=2)
    for seed in range(3):
        sp = recording_split(data, 0.25, seed)
        assert_no_leakage(sp, data)
        tr = {recording_id(data[i]) for i in sp.train}
        assert not tr & {recording_id(data[i]) for i in sp.test}


def test_leakage_check_catches_shared_recording():
    from greensign.data.splits import recording_split
    data = make_dataset(n_classes=6, n_signers=5, reps=4, seed=2)
    sp = recording_split(data, 0.25, 0)
    moved = sp.train[0]                    # its recording siblings stay in training
    bad = Split(sp.train[1:], np.append(sp.test, moved), "recordings")
    with pytest.raises(LeakageError):
        assert_no_leakage(bad, data)
