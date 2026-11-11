"""Learning curves and the size-accuracy trade-off of the transport models.

    python scripts/plot_sizes.py <machine> [results] [reports]

Writes reports/learning_curves_<machine>.png (accuracy on the unseen test signers
against the share of training clips, 3 seeds each, a different random subset per
seed) and reports/transport_size_<machine>.png (accuracy against model size when
each class subspace is capped at 5, 10 or 20 directions), and prints both as tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize  # noqa: E402

ORDER = ["transformer", "svm", "bilstm", "scdt_ns", "lot_ns"]
NAMES = {"svm": "SVM", "lot_ns": "LOT-NS", "scdt_ns": "SCDT-NS", "transformer": "Transformer", "bilstm": "Bi-LSTM"}
COLOURS = {"transformer": "#2a78d6", "svm": "#eb6834", "bilstm": "#eda100", "scdt_ns": "#1baf7a", "lot_ns": "#6250d6"}
MARKERS = {"transformer": "o", "svm": "s", "bilstm": "^", "scdt_ns": "D", "lot_ns": "v"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        sys.exit(__doc__)
    machine = argv[0]
    results = Path(argv[1] if len(argv) > 1 else "results")
    out = Path(argv[2] if len(argv) > 2 else "reports")
    rows = [r for r in summarize.load(results) if r["machine"] == machine and r["protocol"] == "signers"]

    curve = {}
    for r in rows:
        if r["name"] == "size" or (r["name"] == "final" and r["train_fraction"] == 1):
            curve.setdefault(r["model"], []).append((r["train_fraction"], r["accuracy"], r["accuracy_std"], r))
    models = [m for m in ORDER if m in curve]
    if models:
        fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
        print(f"{'model':<12}" + "".join(f"{f:>9.0%}" for f in (0.1, 0.25, 0.5, 1.0)))
        for m in models:
            pts = sorted(curve[m])
            x = [p[0] * 100 for p in pts]
            y = [p[1] * 100 for p in pts]
            e = [p[2] * 100 for p in pts]
            ax.errorbar(x, y, yerr=e, color=COLOURS[m], marker=MARKERS[m], ms=6, lw=2, capsize=3,
                        mec="white", mew=1, label=NAMES[m])
            ax.annotate(NAMES[m], (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
            by = {p[0]: p[1] for p in pts}
            print(f"{NAMES[m]:<12}" + "".join(f"{by[f]:>9.1%}" if f in by else f"{'-':>9}" for f in (0.1, 0.25, 0.5, 1.0)))
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(8, 150)
        ax.set_xlabel("Share of the training clips used (log scale; all 14 training signers kept)", fontsize=9, color=MUTED)
        ax.set_ylabel("Accuracy on unseen signers (%)", fontsize=9, color=MUTED)
        style(ax)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)
        ax.set_title(f"Accuracy as training data shrinks\nBdSLW60, test signers U2, U4, U13, U17; mean ± sd of 3 seeds; {machine}",
                     loc="left", fontsize=10.5, color=INK)
        fig.tight_layout()
        p = out / f"learning_curves_{machine}.png"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {p}\n")

        if all(p[3]["energy_method"] == "rapl" for m in models for p in curve[m]):
            fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
            print(f"{'model':<12}" + "".join(f"{f:>9.0%}" for f in (0.1, 0.25, 0.5, 1.0)) + "   (train Wh, RAPL package)")
            for m in models:
                pts = sorted(curve[m])
                x = [p[3]["train_kwh"] * 1000 for p in pts]
                y = [p[1] * 100 for p in pts]
                ax.plot(x, y, color=COLOURS[m], marker=MARKERS[m], ms=6, lw=2, mec="white", mew=1, label=NAMES[m])
                for p, xi, yi in zip(pts, x, y):
                    ax.annotate(f"{p[0]:.0%}", (xi, yi), xytext=(0, -12), textcoords="offset points",
                                ha="center", fontsize=7, color=MUTED)
                print(f"{NAMES[m]:<12}" + "".join(f"{xi:>9.4f}" for xi in x))
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlabel("Measured energy to train once (Wh, log scale; CPU package, net of idle)", fontsize=9, color=MUTED)
            ax.set_ylabel("Accuracy on unseen signers (%)", fontsize=9, color=MUTED)
            style(ax)
            ax.legend(loc="lower right", frameon=False, fontsize=8.5)
            ax.set_title(f"Accuracy against training energy, at 10, 25, 50 and 100% of the training clips\n"
                         f"Labels give the share of data; mean of 3 seeds; {machine}", loc="left", fontsize=10.5, color=INK)
            fig.tight_layout()
            p = out / f"accuracy_vs_train_energy_sizes_{machine}.png"
            fig.savefig(p, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"wrote {p}\n")

    comp = {}
    for r in rows:
        if r["model"] in ("scdt_ns", "lot_ns") and r["train_fraction"] == 1 and r["name"] in ("compress", "final"):
            dim = r["model_params"].get("max_dim") or "full"
            comp.setdefault(r["model"], []).append((r["model_mb"], r["accuracy"], dim, r))
    if comp:
        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
        print(f"{'model':<10}{'max dims':>10}{'size MB':>10}{'accuracy':>10}{'ms/clip':>9}")
        for m in ("scdt_ns", "lot_ns"):
            if m not in comp:
                continue
            pts = sorted(comp[m], key=lambda p: p[0])
            ax.plot([p[0] for p in pts], [p[1] * 100 for p in pts], color=COLOURS[m], marker=MARKERS[m],
                    ms=6, lw=2, mec="white", mew=1, label=NAMES[m])
            for size, acc, dim, r in pts:
                ax.annotate(f"{dim}" if dim == "full" else f"{dim} dims", (size, acc * 100), xytext=(0, 8),
                            textcoords="offset points", ha="center", fontsize=7.5, color=MUTED)
                print(f"{NAMES[m]:<10}{str(dim):>10}{size:>10.1f}{acc:>10.1%}{r['infer_ms_per_clip']:>9.2f}")
        ref = {r["model"]: r for r in rows if r["name"] == "final" and r["train_fraction"] == 1}
        for m in ("svm", "bilstm", "transformer"):
            if m in ref:
                ax.scatter([ref[m]["model_mb"]], [ref[m]["accuracy"] * 100], color=COLOURS[m], marker=MARKERS[m],
                           s=40, edgecolors="white", linewidths=1, zorder=3)
                ax.annotate(NAMES[m], (ref[m]["model_mb"], ref[m]["accuracy"] * 100), xytext=(7, -3),
                            textcoords="offset points", fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Model size on disk (MB, log scale)", fontsize=9, color=MUTED)
        ax.set_ylabel("Accuracy on unseen signers (%)", fontsize=9, color=MUTED)
        style(ax)
        ax.legend(loc="lower left", frameon=False, fontsize=8.5)
        ax.set_title(f"Smaller transport models: cap on directions per class subspace\nFull training data, unseen signers, mean of 3 seeds; {machine}",
                     loc="left", fontsize=10.5, color=INK)
        fig.tight_layout()
        p = out / f"transport_size_{machine}.png"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
