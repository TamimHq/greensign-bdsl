from pathlib import Path
import json

import numpy as np
import pytest

from greensign.config import ExperimentConfig, load_config
from greensign.energy import EnergyMeter, measure_per_call
from greensign.runner import run

HARD = {"n_classes": 20, "n_signers": 6, "reps": 5, "style": 0.08, "noise": 0.04}


def cfg(**kw) -> ExperimentConfig:
    c = ExperimentConfig(seeds=[0], inference_min_seconds=0.2, use_codecarbon=False)
    c.data.synthetic = HARD
    for k, v in kw.items():
        obj, attr = (c.split, k[6:]) if k.startswith("split_") else (c, k)
        setattr(obj, attr, v)
    return c.validate()


# ---------- config ----------
def test_config_overrides_and_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nsplit: {protocol: random}\n")
    c = load_config(p, {"split.protocol": "signers", "seeds": [4]})
    assert c.split.protocol == "signers" and c.seeds == [4]
    p.write_text("nmae: typo\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(p)


def test_config_hash_is_stable_and_sensitive():
    assert cfg().hash() == cfg().hash()
    assert cfg().hash() != cfg(n_frames=16).hash()


def test_invalid_config_rejected():
    c = ExperimentConfig()
    c.split.protocol = "by_vibes"
    with pytest.raises(ValueError):
        c.validate()


# ---------- energy ----------
def test_energy_fallback_reports_method():
    m = EnergyMeter(use_codecarbon=False)
    with m.measure():
        sum(range(100000))
    assert m.last.method == "time_x_tdp" and m.last.kwh > 0 and m.last.kg_co2e > 0


def test_energy_per_call_normalises_by_items():
    r = measure_per_call(EnergyMeter(use_codecarbon=False), lambda: sum(range(1000)), 10, 0.1)
    assert r["items_measured"] >= 20 and r["kwh_per_1k"] > 0 and r["ms_per_item"] > 0


# ---------- end to end ----------
def test_run_writes_complete_record(tmp_path):
    rec = run(cfg(seeds=[0, 1]), tmp_path)
    saved = json.loads(Path(rec["path"]).read_text(encoding="utf-8"))
    for key in ("config", "config_hash", "data", "environment", "machine", "summary", "seeds"):
        assert key in saved
    assert len(saved["seeds"]) == 2 and saved["data"]["synthetic"] is True
    s = saved["seeds"][0]
    assert 0 <= s["accuracy"] <= 1 and s["train_energy"]["kwh"] > 0
    assert s["inference"]["kwh_per_1k"] > 0 and s["model_bytes"] > 0


def test_model_learns_well_above_chance(tmp_path):
    acc = run(cfg(split_protocol="random"), tmp_path)["summary"]["accuracy_mean"]
    assert acc > 0.8  # chance is 0.05 for 20 classes


def test_unseen_signers_are_not_easier_than_random(tmp_path):
    seeds = [0, 1, 2]
    r = run(cfg(split_protocol="random", seeds=seeds), tmp_path)["summary"]["accuracy_mean"]
    s = run(cfg(split_protocol="signers", seeds=seeds), tmp_path)["summary"]["accuracy_mean"]
    assert s <= r + 1e-9


def test_same_config_same_result(tmp_path):
    a = run(cfg(), tmp_path)["seeds"][0]
    b = run(cfg(), tmp_path)["seeds"][0]
    assert a["accuracy"] == b["accuracy"] and a["split"] == b["split"]


def test_less_training_data_does_not_crash(tmp_path):
    rec = run(cfg(split_train_fraction=0.2), tmp_path)
    assert rec["seeds"][0]["split"]["n_train"] >= 20  # at least one per class
    assert np.isfinite(rec["summary"]["accuracy_mean"])
