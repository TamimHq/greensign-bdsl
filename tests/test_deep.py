import numpy as np
import pytest

torch = pytest.importorskip("torch")

import greensign.models  # noqa: E402,F401
from greensign.config import ExperimentConfig  # noqa: E402
from greensign.data.preprocess import PreprocessConfig, preprocess  # noqa: E402
from greensign.data.splits import random_split, signer_split  # noqa: E402
from greensign.data.synthetic import make_dataset  # noqa: E402
from greensign.models.base import build  # noqa: E402
from greensign.runner import run  # noqa: E402

SMALL = {"bilstm": {"hidden": 16, "layers": 1}, "transformer": {"d_model": 16, "heads": 2, "layers": 1, "ff": 32}}


@pytest.fixture(scope="module")
def data():
    s = make_dataset(n_classes=6, n_signers=5, reps=4, seed=4)
    labels = {c: i for i, c in enumerate(sorted({x.label for x in s}))}
    x, _ = preprocess(s, PreprocessConfig(16))
    return s, x, np.array([labels[v.label] for v in s]), np.array([v.signer for v in s])


@pytest.mark.parametrize("name", ["bilstm", "transformer"])
def test_learns_and_reports(data, name):
    s, x, y, _ = data
    sp = random_split(s, 0.25, 0)
    m = build(name, seed=0, max_epochs=30, lr=3e-3, **SMALL[name]).fit(x[sp.train], y[sp.train])
    acc = (m.predict(x[sp.test]) == y[sp.test]).mean()
    assert acc > 0.5                                   # chance is 1/6
    assert m.n_parameters() > 0 and m.size_bytes() > 0
    log = m.train_log
    assert log["recipe"] == "cosine, 30 epochs" and log["epochs_run"] == 30
    assert log["history"][-1]["lr"] < 1e-5                # cosine decayed to ~0


@pytest.mark.parametrize("name", ["bilstm", "transformer"])
def test_same_seed_same_model(data, name):
    s, x, y, _ = data
    kw = dict(seed=1, max_epochs=5, **SMALL[name])
    a = build(name, **kw).fit(x, y).predict(x)
    b = build(name, **kw).fit(x, y).predict(x)
    np.testing.assert_array_equal(a, b)


def test_signer_validation_and_refit(data):
    s, x, y, g = data
    sp = signer_split(s, ["U1"], 1, 0)
    m = build("bilstm", seed=0, max_epochs=8, patience=3, val_fraction=0.25, early_stopping=True,
              **SMALL["bilstm"])
    m.fit(x[sp.train], y[sp.train], groups=g[sp.train])
    log = m.train_log
    assert log["val_by"] == "signers" and log["refit"] is True
    held_out_signer_sizes = {int((g[sp.train] == u).sum()) for u in np.unique(g[sp.train])}
    assert log["n_val"] in held_out_signer_sizes          # exactly one whole training signer


def test_too_little_data_trains_without_validation():
    s = make_dataset(n_classes=3, n_signers=1, reps=1, seed=0)     # one clip per class
    x, _ = preprocess(s, PreprocessConfig(8))
    m = build("bilstm", seed=0, max_epochs=3, early_stopping=True, **SMALL["bilstm"]).fit(x, np.arange(3))
    assert m.train_log["val_by"] == "none" and m.train_log["epochs_run"] == 3


def test_runner_records_training_log(tmp_path):
    c = ExperimentConfig(model="transformer", seeds=[0], inference_min_seconds=0.1, use_codecarbon=False,
                         n_frames=16, model_params={"max_epochs": 4, **SMALL["transformer"]})
    c.data.synthetic = {"n_classes": 5, "n_signers": 5, "reps": 3}
    c.split.protocol = "signers"
    rec = run(c.validate(), tmp_path)
    seed = rec["seeds"][0]
    assert seed["train_log"]["recipe"] == "cosine, 4 epochs" and len(seed["train_curve"]) == 4
    assert seed["n_parameters"] > 0 and seed["train_energy"]["kwh"] > 0
