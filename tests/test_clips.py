import json

import numpy as np
import pytest

from greensign.data import io, quality
from greensign.data.preprocess import PreprocessConfig, mirror, preprocess, preprocess_sample
from greensign.data.schema import DataContractError, HOLISTIC_DIM, PART_POINTS
from greensign.data.synthetic import make_dataset


@pytest.mark.parametrize("vid,expected", [
    ("ac/U5W215F_trial_5_R", {"signer": "U5", "label": "W215", "view": "F", "trial": 5, "hand": "R", "gloss": "ac"}),
    ("x/y/U12W1F_trial_10_L", {"signer": "U12", "label": "W1", "view": "F", "trial": 10, "hand": "L", "gloss": "y"}),
    ("W1-2/U10W1F", {"signer": "U10", "label": "W1", "view": "F", "gloss": "W1-2"}),
    ("dengue/U1W357F_1_trial_0_L", {"signer": "U1", "label": "W357", "view": "F", "session": 1, "trial": 0,
                                    "hand": "L", "gloss": "dengue"}),
    ("doctor/U18W358FL_trial_0_R", {"signer": "U18", "label": "W358", "view": "FL", "trial": 0, "hand": "R",
                                    "gloss": "doctor"}),
])
def test_parse_clip_id(vid, expected):
    assert io.parse_clip_id(vid) == expected


@pytest.mark.parametrize("vid", ["ac/readme", "ac/W215U5F_trial_1_R", "ac/U5W215F_trial_x_R"])
def test_parse_clip_id_rejects_other_names(vid):
    assert io.parse_clip_id(vid) is None


def _pack(tmp_path, ids, lengths):
    frames = np.random.default_rng(0).normal(0, 1, (sum(lengths), HOLISTIC_DIM)).astype(np.float16)
    p = tmp_path / "clips.npz"
    np.savez_compressed(p, frames=frames[:, list(range(99)) + list(range(1503, 1629))],
                        lengths=np.array(lengths), ids=np.array(json.dumps(ids)), dtype=np.array("float16"))
    return p


def test_load_extracted_parses_and_reports_skips(tmp_path):
    p = _pack(tmp_path, ["ac/U5W215F_trial_5_R", "ac/notes", "bd/U2W3F_trial_1_L", "bd/U2W3F_trial_2_L"], [10, 5, 8, 2])
    samples, skipped = io.load_extracted(p)
    assert [s.sample_id for s in samples] == ["ac/U5W215F_trial_5_R", "bd/U2W3F_trial_1_L"]
    assert samples[1].meta["hand"] == "L" and samples[1].label == "W3" and samples[1].signer == "U2"
    assert samples[0].x.dtype == np.float32 and samples[0].x.shape == (10, 225)
    assert len(skipped) == 2 and any("notes" in s for s in skipped) and any("2 frames" in s for s in skipped)


def test_load_extracted_rejects_corrupt(tmp_path):
    p = _pack(tmp_path, ["ac/U5W215F_trial_5_R"], [10])
    z = dict(np.load(p))
    z["lengths"] = np.array([11])
    np.savez(tmp_path / "bad.npz", **z)
    with pytest.raises(DataContractError):
        io.load_extracted(tmp_path / "bad.npz")


def test_mirror_is_an_involution_and_swaps_hands():
    pts = np.random.default_rng(1).normal(0, 1, (5, 75, 3))
    np.testing.assert_allclose(mirror(mirror(pts)), pts)
    m = mirror(pts)
    r, l = list(PART_POINTS["right"]), list(PART_POINTS["left"])
    np.testing.assert_allclose(m[:, l, 0], -pts[:, r, 0])
    np.testing.assert_allclose(m[:, l, 1:], pts[:, r, 1:])
    np.testing.assert_allclose(m[:, 11], pts[:, 12] * [-1, 1, 1])   # shoulders swap


def test_left_handed_clip_matches_right_handed_after_mirroring():
    # Same sign, two signers with no personal style: they start the sign from the same pose,
    # so after mirroring the left-handed clip's first frame equals the right-handed one.
    data = make_dataset(n_classes=2, n_signers=2, reps=1, left_handed=1, noise=0.0, style=0.0,
                        missing_hand_prob=0.0, seed=3)
    by = {(s.label, s.meta["hand"]): s for s in data}
    cfg = PreprocessConfig(n_frames=20)
    r, _ = preprocess_sample(by[("W1", "R")], cfg)
    l, info = preprocess_sample(by[("W1", "L")], cfg)
    assert info["mirrored"]
    np.testing.assert_allclose(l.reshape(20, 75, 3)[0], r.reshape(20, 75, 3)[0], atol=1e-5)
    raw, _ = preprocess_sample(by[("W1", "L")], PreprocessConfig(n_frames=20, mirror_left=False))
    assert np.abs(raw.reshape(20, 75, 3)[:, list(PART_POINTS["right"])]).sum() == 0


def test_mirroring_helps_unseen_left_handed_signers():
    """Leave each left-handed signer out in turn, over two datasets: mirroring must help on average."""
    import greensign.models  # noqa: F401
    from greensign.data.splits import signer_split
    from greensign.models.base import build
    gain = []
    for seed in (0, 1):
        data = make_dataset(n_classes=12, n_signers=6, reps=4, style=0.05, noise=0.03, left_handed=2, seed=seed)
        labels = {c: i for i, c in enumerate(sorted({s.label for s in data}))}
        y = np.array([labels[s.label] for s in data])
        acc = {}
        for m in (True, False):
            x, _ = preprocess(data, PreprocessConfig(32, mirror_left=m))
            for u in ("U5", "U6"):
                sp = signer_split(data, [u], 1, 0)
                acc[m, u] = (build("svm").fit(x[sp.train], y[sp.train]).predict(x[sp.test]) == y[sp.test]).mean()
        gain += [acc[True, u] - acc[False, u] for u in ("U5", "U6")]
    assert np.mean(gain) > 0.15, gain


def test_quality_report_flags_bad_clips():
    data = make_dataset(n_classes=3, n_signers=3, reps=2, left_handed=1, seed=2)
    bad = data[0]
    bad.x[:, 162:] = 0.0              # signing hand never detected
    r = quality.report(data)
    assert r["n_clips"] == 18 and r["n_signers"] == 3 and r["hand_by_signer"]["U3"] == {"L": 6}
    assert r["flagged"]["count"] >= 1 and bad.sample_id in [f["id"] for f in r["flagged"]["examples"]]
    md = quality.to_markdown(r)
    assert "| U3 | 6 | 0 | 6 |" in md
