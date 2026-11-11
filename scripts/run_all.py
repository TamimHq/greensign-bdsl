"""Run the whole benchmark on this machine, one job at a time. Works on Windows, Linux and Colab.

Usage:
  python scripts/run_all.py                    # final + recordings + folds, then the summary
  python scripts/run_all.py --with-tuning      # also re-run hyperparameter tuning first
  python scripts/run_all.py --suites final     # only the fixed unseen-signer runs
  python scripts/run_all.py --dry-run          # list the jobs and which are already done

Suites:
  tune        scripts/tune.py on validation signers (about 45 min on 2 cores)
  final       5 models x 3 seeds on the fixed unseen signers U2, U4, U13, U17
  recordings  5 models x 3 seeds with whole recordings held out
  folds       5-fold signer rotation for SVM, SCDT-NS and LOT-NS (every signer tested once)
  sizes       data efficiency: every model trained on 10%, 25% and 50% of the training clips
              (per class, a different random subset per seed), same unseen test signers
  compress    transport models with their class subspaces capped at 5, 10 and 20 directions
              (size vs accuracy curve; not used to choose the final settings)

Safe to stop and restart: a job whose record already exists in results/<machine>/
is skipped, so after an interruption just run the same command again.
Each job runs in its own Python process, so energy readings do not mix.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from greensign import hardware  # noqa: E402
from greensign.config import load_config  # noqa: E402
from greensign.runner import record_path  # noqa: E402

MODELS = ["svm", "scdt_ns", "lot_ns", "bilstm", "transformer"]
FOLD_MODELS = ["svm", "scdt_ns", "lot_ns"]
FRACTIONS = [0.1, 0.25, 0.5]
MAX_DIMS = [5, 10, 20]
FOLDS = ["[U4,U6,U11,U16]", "[U1,U10,U15,U18]", "[U7,U8,U12,U14]", "[U3,U5,U9]", "[U2,U13,U17]"]


def jobs_for(suite: str, models: list[str]) -> list[tuple[str, list[str]]]:
    if suite == "final":
        return [(f"configs/clips_{m}.yaml", []) for m in models]
    if suite == "recordings":
        return [(f"configs/clips_{m}.yaml", ["split.protocol=recordings"]) for m in models]
    if suite == "folds":
        return [(f"configs/clips_{m}.yaml", [f"name=fold{k}", "seeds=[0]", f"split.test_signers={f}"])
                for m in models if m in FOLD_MODELS for k, f in enumerate(FOLDS)]
    if suite == "sizes":
        return [(f"configs/clips_{m}.yaml", ["name=size", f"split.train_fraction={f}"])
                for m in models for f in FRACTIONS]
    if suite == "compress":
        return [(f"configs/clips_{m}.yaml", ["name=compress", f"model_params.max_dim={d}"])
                for m in models if m in ("scdt_ns", "lot_ns") for d in MAX_DIMS]
    raise ValueError(suite)


def parse_overrides(items):
    import yaml
    return {k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in items)}


def stream(cmd: list[str], log) -> int:
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in proc.stdout:
        if "codecarbon" in line.lower():
            continue
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    return proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", default="final,recordings,folds")
    ap.add_argument("--with-tuning", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    suites = [s for s in a.suites.split(",") if s]
    if a.with_tuning and "tune" not in suites:
        suites.insert(0, "tune")
    models = [m for m in a.models.split(",") if m]
    bad = [m for m in models if m not in MODELS] + [s for s in suites if s not in {"tune", "final", "recordings", "folds", "sizes", "compress"}]
    if bad:
        ap.error(f"unknown: {bad}")
    if not (ROOT / "data/bdslw60_clips_pose_hands.npz").exists():
        sys.exit("data/bdslw60_clips_pose_hands.npz not found. Put the Kaggle file in the data/ folder first.")

    machine = hardware.machine_info(a.threads)
    print(f"machine: {machine['label']} | {machine['cpu_model']} | {machine['usable_cpus']} CPUs | "
          f"{machine['ram_gb']} GB | threads used: {a.threads} | RAPL: {machine['rapl']} | "
          f"watts/thread: {machine['watts_per_thread']}")
    if machine["rapl"] == "present-no-permission":
        print("  note: RAPL counters exist but are not readable; run with sudo to record measured energy.")

    plan = []
    for suite in suites:
        if suite == "tune":
            done = all((ROOT / "results" / machine["label"] / f"tuning_{m}.json").exists() for m in models)
            plan.append(("tune", [sys.executable, "scripts/tune.py", *models, "--threads", str(a.threads)], done))
            continue
        for cfg_path, ov in jobs_for(suite, models):
            ov = ov + [f"threads={a.threads}"]
            cfg = load_config(ROOT / cfg_path, parse_overrides(ov))
            done = record_path(cfg, machine, ROOT / "results").exists()
            label = f"{suite}: {cfg.model} {' '.join(o for o in ov if not o.startswith('threads'))}".strip()
            plan.append((label, [sys.executable, "scripts/run_experiment.py", cfg_path, *ov], done))

    todo = [p for p in plan if not p[2]]
    print(f"{len(plan)} jobs, {len(plan) - len(todo)} already done, {len(todo)} to run\n")
    for label, _, done in plan:
        print(f"  [{'done' if done else '    '}] {label}")
    if a.dry_run:
        return 0

    log_dir = ROOT / "logs" / machine["label"]
    log_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    with (log_dir / "run_all.log").open("a", encoding="utf-8") as log:
        t_all = time.time()
        for i, (label, cmd, _) in enumerate(todo, 1):
            head = f"\n=== [{i}/{len(todo)}] {time.strftime('%H:%M:%S')} start: {label}\n"
            print(head, end="")
            log.write(head)
            t0 = time.time()
            code = stream(cmd, log)
            tail = f"=== done in {time.time() - t0:.0f}s (exit {code}): {label}\n"
            print(tail, end="")
            log.write(tail)
            if code != 0:
                failed.append(label)
        print(f"\nall jobs finished in {(time.time() - t_all) / 60:.1f} min")

    if any(s != "tune" for s in suites):
        with (log_dir / "summary.log").open("w", encoding="utf-8") as slog:
            stream([sys.executable, "scripts/summarize.py", "results", "reports"], slog)
    if failed:
        print(f"\n{len(failed)} job(s) failed: {failed}\nSee logs/{machine['label']}/run_all.log")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
