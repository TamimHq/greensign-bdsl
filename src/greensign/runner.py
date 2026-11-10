"""Run one experiment config across its seeds and write a full, reproducible record."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from . import models  # noqa: F401 - registers models
from .config import ExperimentConfig
from .data import io, synthetic
from .data.preprocess import PreprocessConfig, preprocess
from .data.schema import Sample
from .data.splits import assert_no_leakage, random_split, recording_split, signer_split, subsample_train
from . import hardware
from .energy import EnergyMeter, measure_per_call
from .models.base import build


def load_samples(cfg: ExperimentConfig) -> list[Sample]:
    d = cfg.data
    load_samples.last_skipped = []
    if d.source == "synthetic":
        return synthetic.make_dataset(**d.synthetic)
    if d.source == "packed":
        return io.load_packed(d.path)
    if d.source == "extracted":
        samples, skipped = io.load_extracted(d.path, d.name_pattern or io.CLIP_NAME_PATTERN)
    else:
        samples, skipped = io.load_npy_tree(d.path, d.name_pattern or io.DEFAULT_NAME_PATTERN)
    load_samples.last_skipped = skipped
    if skipped:
        print(f"[warn] skipped {len(skipped)} files, e.g. {skipped[0]}", file=sys.stderr)
    return samples


def data_fingerprint(samples: list[Sample]) -> str:
    h = hashlib.sha256()
    for s in sorted(samples, key=lambda s: s.sample_id):
        h.update(f"{s.sample_id}|{s.label}|{s.signer}|{s.x.shape}".encode())
        h.update(np.ascontiguousarray(s.x[:: max(1, s.x.shape[0] // 4)]).tobytes())
    return h.hexdigest()[:12]


def environment() -> dict:
    pkgs = {}
    for p in ("numpy", "scikit-learn", "codecarbon", "pytranskit", "torch"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(), "packages": pkgs}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def make_split(samples, cfg: ExperimentConfig, seed: int):
    sp = cfg.split
    if sp.protocol == "random":
        split = random_split(samples, sp.test_size, seed)
    elif sp.protocol == "recordings":
        split = recording_split(samples, sp.test_size, seed)
    else:
        split = signer_split(samples, sp.test_signers, sp.n_test_signers, seed)
    split = subsample_train(split, samples, sp.train_fraction, seed)
    assert_no_leakage(split, samples)
    return split


def make_meter(cfg: ExperimentConfig, machine: dict, idle_seconds: float = 10.0) -> EnergyMeter:
    """Meter with every energy figure this machine allows. On a machine with readable
    RAPL counters, first measures idle power of the package and of psys (same window),
    and stores both in `machine`."""
    rapl, psys = hardware.Rapl(), hardware.Rapl("psys")
    idle = psys_idle = None
    if rapl.available or psys.available:
        a = rapl.read_uj() if rapl.available else None
        b = psys.read_uj() if psys.available else None
        t0 = time.perf_counter()
        time.sleep(idle_seconds)
        dt = time.perf_counter() - t0
        idle = rapl.joules_between(a, rapl.read_uj()) / dt if rapl.available else None
        psys_idle = psys.joules_between(b, psys.read_uj()) / dt if psys.available else None
    machine["idle_watts"], machine["psys_idle_watts"] = idle, psys_idle
    return EnergyMeter(cfg.country_iso, cfg.use_codecarbon, machine.get("watts_per_thread"),
                       rapl, idle, psys, psys_idle)


def record_path(cfg: ExperimentConfig, machine: dict, out_dir=None) -> Path:
    return Path(out_dir or cfg.output_dir) / machine["label"] / f"{cfg.name}-{cfg.model}-{cfg.hash()}.json"


def run_seed(cfg: ExperimentConfig, samples, x_all, y_all, classes, seed: int,
             meter: EnergyMeter | None = None) -> dict:
    set_seed(seed)
    split = make_split(samples, cfg, seed)
    model = build(cfg.model, **{**cfg.model_params, "seed": seed})
    meter = meter or EnergyMeter(cfg.country_iso, cfg.use_codecarbon)

    groups = np.array([samples[i].signer for i in split.train]) if split.protocol == "signers" else None
    with meter.measure():
        model.fit(x_all[split.train], y_all[split.train], groups=groups)
    train_energy = meter.last.as_dict()

    x_te, y_te = x_all[split.test], y_all[split.test]
    pred = model.predict(x_te)
    inference = measure_per_call(meter, lambda: model.predict(x_te), len(x_te), cfg.inference_min_seconds)

    test_signers = np.array([samples[i].signer for i in split.test])
    per_signer = {u: float((pred[test_signers == u] == y_te[test_signers == u]).mean())
                  for u in sorted(set(test_signers), key=lambda u: (len(u), u))}
    return {
        "seed": seed,
        "accuracy_by_test_signer": per_signer,
        "split": {"protocol": split.protocol, "n_train": int(len(split.train)),
                  "n_test": int(len(split.test)), "test_signers": list(split.test_signers)},
        "accuracy": float(accuracy_score(y_te, pred)),
        "macro_f1": float(f1_score(y_te, pred, average="macro", labels=np.unique(y_te))),
        "train_energy": train_energy,
        "inference": inference,
        "train_log": {k: v for k, v in getattr(model, "train_log", {}).items() if k != "history"},
        "train_curve": getattr(model, "train_log", {}).get("history"),
        "n_parameters": model.n_parameters(),
        "model_bytes": model.size_bytes(),
    }


def run(cfg: ExperimentConfig, out_dir: str | Path | None = None) -> dict:
    hardware.limit_threads(cfg.threads)
    machine = hardware.machine_info(cfg.threads)
    meter = make_meter(cfg, machine)
    samples = load_samples(cfg)
    if not samples:
        raise ValueError("dataset is empty")
    x_all, prep_info = preprocess(samples, PreprocessConfig(n_frames=cfg.n_frames, mirror_left=cfg.mirror_left))
    classes = sorted({s.label for s in samples}, key=lambda c: (len(c), c))
    index = {c: i for i, c in enumerate(classes)}
    y_all = np.array([index[s.label] for s in samples])

    t0 = time.time()
    seeds = [run_seed(cfg, samples, x_all, y_all, classes, s, meter) for s in cfg.seeds]
    acc = np.array([r["accuracy"] for r in seeds])
    kwh = np.array([r["train_energy"]["kwh"] for r in seeds])
    hand_missing = np.mean([i.get("right_missing_frac", 0) for i in prep_info])

    record = {
        "run_id": f"{cfg.name}-{cfg.model}-{cfg.hash()}",
        "created_unix": int(t0),
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "data": {"fingerprint": data_fingerprint(samples), "n_samples": len(samples),
                 "n_classes": len(classes), "n_signers": len({s.signer for s in samples}),
                 "mean_right_hand_missing_frac": float(hand_missing),
                 "synthetic": cfg.data.source == "synthetic"},
        "environment": environment(),
        "machine": machine,
        "skipped": {"count": len(load_samples.last_skipped), "examples": load_samples.last_skipped[:20]},
        "summary": {"accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std(ddof=0)),
                    "train_kwh_mean": float(kwh.mean()),
                    "energy_method": seeds[0]["train_energy"]["method"],
                    "train_cpu_seconds_mean": float(np.mean([r["train_energy"]["cpu_seconds"] for r in seeds]))},
        "seeds": seeds,
    }
    path = record_path(cfg, machine, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    record["path"] = str(path)
    return record
