"""Usage: python scripts/tune.py MODEL [MODEL ...]

Chooses each model's hyperparameters on VALIDATION signers only:
  * the fixed test signers (TEST_SIGNERS) are removed first and never touched;
  * 3 of the remaining training signers are held out for validation;
  * each grid setting is trained on the rest and scored on validation accuracy.
Ties (within 0.5 points of the best) go to the setting listed first in the grid;
each grid lists its cheapest setting first. (Not "lowest measured energy": that
jitters between runs and would make the choice depend on noise.) The chosen
setting is checked against the model's config in configs/ and any mismatch is
printed, so the configs and the tuning record cannot silently disagree. Writes results/tuning_<model>.json,
including the energy every setting used, so the tuning cost can be reported.
Uses 2 threads (like the experiment configs); writes to results/<machine>/.

Usage: python scripts/tune.py MODEL [MODEL ...] [--threads N] [--caps]

--caps (scdt_ns, lot_ns only): keep the model's tuned settings from configs/ and
choose the cap on directions per class subspace (max_dim) the same way, smallest
cap first, "full" last. Writes results/<machine>/tuning_cap_<model>.json.
"""
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

import greensign.models  # noqa: F401
from greensign import hardware
from greensign.data import io
from greensign.data.preprocess import PreprocessConfig, preprocess
from greensign.runner import make_meter
from greensign.config import ExperimentConfig, load_config
from greensign.models.base import build

DATA = "data/bdslw60_clips_pose_hands.npz"
TEST_SIGNERS = ["U13", "U17", "U2", "U4"]
N_VAL_SIGNERS, VAL_SEED = 3, 100
GRIDS = {
    "svm": {"C": [1.0, 10.0, 100.0]},
    "bilstm": {"max_epochs": [30, 60, 100]},
    "transformer": {"max_epochs": [30, 60, 100]},
    "scdt_ns": {"energy": [0.9, 0.95, 0.99], "include_mass": [False, True]},
    "lot_ns": {"time_weight": [0.5, 1.0, 2.0, 4.0]},
}
CAPS = [5, 10, 15, 20, 30, None]           # None = no cap (the model as published)


def main(models, threads=2, caps=False):
    hardware.limit_threads(threads)
    machine = hardware.machine_info(threads)
    meter = make_meter(ExperimentConfig(), machine)
    out_dir = Path("results") / machine["label"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"machine {machine['label']} ({machine['cpu_model']}), threads {threads}, RAPL {machine['rapl']}")
    samples, _ = io.load_extracted(DATA)
    x, _ = preprocess(samples, PreprocessConfig(n_frames=32, mirror_left=True))
    classes = sorted({s.label for s in samples}, key=lambda c: (len(c), c))
    y = np.array([classes.index(s.label) for s in samples])
    signer = np.array([s.signer for s in samples])
    pool = sorted(set(signer) - set(TEST_SIGNERS), key=lambda u: int(u[1:]))
    val_signers = sorted(np.random.default_rng(VAL_SEED).choice(pool, N_VAL_SIGNERS, replace=False).tolist())
    tr = np.flatnonzero(np.isin(signer, pool) & ~np.isin(signer, val_signers))
    va = np.flatnonzero(np.isin(signer, val_signers))
    assert not set(signer[tr]) & set(signer[va]) and not (set(signer[tr]) | set(signer[va])) & set(TEST_SIGNERS)
    print(f"train {len(tr)} clips ({len(pool) - N_VAL_SIGNERS} signers) | val {len(va)} clips {val_signers} | "
          f"test signers {TEST_SIGNERS} untouched")

    for name in models:
        fixed = load_config(f"configs/clips_{name}.yaml").model_params if caps else {}
        grid = {"max_dim": CAPS} if caps else GRIDS[name]
        rows = []
        for values in product(*grid.values()):
            params = {**fixed, **dict(zip(grid, values))}
            m = build(name, seed=0, **params)
            with meter.measure():
                m.fit(x[tr], y[tr], groups=signer[tr])
            acc = float((m.predict(x[va]) == y[va]).mean())
            rows.append({"params": params, "val_acc": acc, **{f"train_{k}": v for k, v in meter.last.as_dict().items()}})
            print(f"  {name} {params}: val {acc:.3f}, {meter.last.seconds:.0f}s, {meter.last.kwh * 1000:.3f} Wh", flush=True)
        best_acc = max(r["val_acc"] for r in rows)
        best = next(r for r in rows if r["val_acc"] >= best_acc - 0.005)       # grid order, cheapest first
        out = {"model": name, "test_signers": TEST_SIGNERS, "val_signers": val_signers,
               "n_train": int(len(tr)), "n_val": int(len(va)), "grid": grid, "rows": rows,
               "chosen": best["params"], "chosen_val_acc": best["val_acc"],
               "tuning_kwh_total": float(sum(r["train_kwh"] for r in rows)),
               "tuning_cpu_seconds_total": float(sum(r["train_cpu_seconds"] for r in rows)),
               "threads": threads, "machine": machine, "created_unix": int(time.time())}
        (out_dir / f"tuning_{'cap_' if caps else ''}{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"=> {name}: chosen {best['params']} (val {best['val_acc']:.3f}); "
              f"tuning energy {out['tuning_kwh_total'] * 1000:.2f} Wh", flush=True)
        if caps:
            continue
        cfg_params = load_config(f"configs/clips_{name}.yaml").model_params
        diff = {k: (v, cfg_params.get(k)) for k, v in best["params"].items() if cfg_params.get(k) != v}
        print("   config check: " + (f"matches configs/clips_{name}.yaml" if not diff
                                     else f"MISMATCH (tuned, config): {diff}"), flush=True)


if __name__ == "__main__":
    args, threads = sys.argv[1:], 2
    caps = "--caps" in args
    args = [a for a in args if a != "--caps"]
    if "--threads" in args:
        i = args.index("--threads")
        threads = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    if not args or any(m not in GRIDS for m in args) or (caps and set(args) - {"scdt_ns", "lot_ns"}):
        print(__doc__, "\nmodels:", ", ".join(GRIDS))
        sys.exit(2)
    main(args, threads, caps)
