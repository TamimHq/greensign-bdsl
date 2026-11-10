"""Measured vs estimated training energy on the one machine that measures (Ubuntu + RAPL).

    python scripts/plot_energy_methods.py [results/i3-1115g4-ubuntu] [reports]

All four figures come from the same training runs (unseen signers, 3 seeds, mean),
so the only difference between them is how energy is obtained.
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ORDER = ["svm", "lot_ns", "scdt_ns", "transformer", "bilstm"]
NAMES = {"svm": "SVM", "lot_ns": "LOT-NS", "scdt_ns": "SCDT-NS", "transformer": "Transformer", "bilstm": "Bi-LSTM"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"
SERIES = [  # key, label, colour, marker
    ("rapl_kwh_net", "Measured: CPU package (RAPL)", INK, "o"),
    ("psys_kwh_net", "Measured: whole laptop board (psys)", "#1baf7a", "D"),
    ("kwh", "CodeCarbon estimate (28 W chip)", "#eb6834", "^"),
    ("kwh_cpu_time", "CPU-time estimate (3.75 W/thread)", "#2a78d6", "s"),
]


def load(folder: Path) -> dict:
    out = {}
    for f in glob.glob(str(folder / "final-*.json")):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        if r["config"]["split"]["protocol"] != "signers":
            continue
        e = [s["train_energy"] for s in r["seeds"]]
        out[r["config"]["model"]] = {k: st.mean(x[k] for x in e) * 1000 for k, *_ in SERIES}   # Wh
    return out


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    folder = Path(argv[0] if argv else "results/i3-1115g4-ubuntu")
    out_dir = Path(argv[1] if len(argv) > 1 else "reports")
    data = load(folder)
    models = [m for m in ORDER if m in data]

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
    for i, m in enumerate(models):
        vals = [data[m][k] for k, *_ in SERIES]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=2, zorder=1)
    for key, label, colour, marker in SERIES:
        ax.scatter([data[m][key] for m in models], range(len(models)), s=70 if key == "rapl_kwh_net" else 55,
                   color=colour, marker=marker, label=label, zorder=3, edgecolors="white", linewidths=1.2)
    for i, m in enumerate(models):                      # label the measured value only
        v = data[m]["rapl_kwh_net"]
        ax.annotate(f"{v:.3g} Wh", (v, i), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models], fontsize=10, color=INK)
    ax.set_ylim(len(models) - 0.4, -0.6)
    ax.set_xlabel("Energy to train once (Wh, log scale; net of idle)", fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8, which="both")
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Same training runs, four energy figures\nDell i3-1115G4, Ubuntu 24.04, 2 threads, unseen signers, mean of 3 seeds",
                 loc="left", fontsize=10.5, color=INK)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "energy_methods_ubuntu.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(f"wrote {path}")
    for m in models:
        d = data[m]
        print(f"{NAMES[m]:12} measured {d['rapl_kwh_net']:.4f} Wh | CodeCarbon x{d['kwh'] / d['rapl_kwh_net']:.2f} | "
              f"CPU-time x{d['kwh_cpu_time'] / d['rapl_kwh_net']:.2f} | board x{d['psys_kwh_net'] / d['rapl_kwh_net']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
