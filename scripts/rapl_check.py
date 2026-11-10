"""Show every RAPL energy counter on this machine and what each one reads (Linux, run with sudo).

    sudo env "PATH=$PATH" GREENSIGN_MACHINE=i3-1115g4-ubuntu python scripts/rapl_check.py

Takes about 2 minutes: 20 s idle, then 30 s of 2-thread matrix work, then 30 s of
2-thread PyTorch training-like work. For every counter (package, psys, the MMIO copy
of the package, sub-domains) it prints the average watts in each phase, and what
v0.2.0 added up ("intel-rapl:N" top-level zones, which on laptops include psys).
Saves results/<machine>/rapl_check.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from greensign import hardware  # noqa: E402

THREADS = 2


def zones():
    out = []
    for d in sorted(hardware.Rapl.ROOT.glob("*-rapl*:*")):
        try:
            name = (d / "name").read_text().strip()
            rng = int((d / "max_energy_range_uj").read_text())
            int((d / "energy_uj").read_text())
        except (OSError, ValueError):
            continue
        out.append((d, name, rng))
    return out


def read(zs):
    return [int((d / "energy_uj").read_text()) for d, _, _ in zs]


def watts(zs, a, b, dt):
    return [((y - x) if y >= x else y + rng - x) / 1e6 / dt for (_, _, rng), x, y in zip(zs, a, b)]


def phase(zs, label, work, seconds):
    a, t0 = read(zs), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        work()
    dt = time.perf_counter() - t0
    w = watts(zs, a, read(zs), dt)
    print(f"  {label:<14}" + "".join(f"{x:>19.2f}" for x in w))
    return w


def main():
    hardware.limit_threads(THREADS)
    zs = zones()
    if not zs:
        sys.exit("No readable RAPL counters. On Linux, run with sudo (see the usage line at the top).")
    machine = hardware.machine_info(THREADS)
    print(f"machine {machine['label']} | {machine['cpu_model']} | threads {THREADS}")
    print("\nzone".ljust(17) + "".join(f"{d.name:>19}" for d, _, _ in zs))
    print(" name".ljust(16) + "".join(f"{n:>19}" for _, n, _ in zs))

    import numpy as np
    m = np.random.default_rng(0).standard_normal((800, 800))
    blas = lambda: m @ m  # noqa: E731
    try:
        import torch
        net = torch.nn.Sequential(torch.nn.Linear(225, 256), torch.nn.ReLU(), torch.nn.Linear(256, 60))
        opt = torch.optim.Adam(net.parameters())
        xb, yb = torch.randn(256, 225), torch.randint(0, 60, (256,))

        def train_step():
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(xb), yb).backward()
            opt.step()
    except ImportError:
        train_step = None

    print("\naverage watts")
    res = {"idle": phase(zs, "idle", lambda: time.sleep(0.2), 20)}
    res["numpy 2 threads"] = phase(zs, "numpy 2 thr", blas, 30)
    if train_step:
        res["torch 2 threads"] = phase(zs, "torch 2 thr", train_step, 30)

    old = [i for i, (d, _, _) in enumerate(zs) if d.name.startswith("intel-rapl:") and d.name.count(":") == 1]
    pkg = [i for i, (d, n, _) in enumerate(zs) if n.startswith("package") and "mmio" not in d.name and d.name.count(":") == 1]
    psys = [i for i, (_, n, _) in enumerate(zs) if n == "psys"]
    print("\nwhat each figure adds up (net = phase minus idle):")
    summary = {}
    for k, w in res.items():
        if k == "idle":
            continue
        net = lambda idx: sum(w[i] - res["idle"][i] for i in idx)  # noqa: E731
        row = {"v0.2.0 sum (net W)": net(old), "package (net W)": net(pkg), "psys (net W)": net(psys) if psys else None}
        row["v0.2.0 / package"] = row["v0.2.0 sum (net W)"] / row["package (net W)"] if row["package (net W)"] else None
        summary[k] = row
        print(f"  {k}: " + ", ".join(f"{a} {b:.2f}" if b is not None else f"{a} -" for a, b in row.items()))

    out = ROOT / "results" / machine["label"] / "rapl_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"machine": machine, "zones": [{"zone": d.name, "name": n} for d, n, _ in zs],
                               "watts": res, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
