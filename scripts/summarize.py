"""Usage: python scripts/summarize.py [RESULTS_DIR] [OUT_DIR]

Collects run records from RESULTS_DIR/<machine>/ (folders starting with "archive"
are ignored) and writes, to OUT_DIR:
  results.md / results.csv            one table per machine + a cross-machine comparison
  accuracy_vs_energy_<machine>.png    accuracy against training energy, per machine
  accuracy_vs_cpu_seconds.png         all machines on one machine-neutral axis

Energy column: the best figure each record has, in this order:
  rapl      measured CPU package energy minus idle (Linux RAPL)
  cpu_time  CPU-seconds x the chip's rated watts per hardware thread
  codecarbon / time_x_tdp   CodeCarbon's estimate (can be far off on cloud VMs)
Synthetic runs are left out. For repeated runs of the same job, the newest wins.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {"svm": "SVM", "bilstm": "Bi-LSTM", "transformer": "Transformer",
          "scdt_ns": "SCDT-NS", "lot_ns": "LOT-NS"}
PROTOCOLS = {"signers": "unseen signers", "signers_cv": "unseen signers, 5-fold rotation",
             "recordings": "held-out recordings", "random": "random clips"}
COLORS = {"svm": "#8172B3", "bilstm": "#4C72B0", "transformer": "#55A868", "scdt_ns": "#C44E52", "lot_ns": "#DD8452"}
MARKERS = ["o", "s", "^", "D", "v", "P"]


def best_energy(e: dict) -> tuple[float, str]:
    """(kWh, method) from a train_energy dict or an inference dict."""
    for key, method in (("rapl_kwh_net", "rapl"), ("kwh_cpu_time", "cpu_time"),
                        ("rapl_kwh_net_per_1k", "rapl"), ("kwh_cpu_time_per_1k", "cpu_time")):
        if e.get(key) is not None:
            return e[key], method
    return (e["kwh"] if "kwh" in e else e["kwh_per_1k"]), e.get("method", "codecarbon")


def machine_of(path: Path, r: dict, root: Path) -> str:
    if r.get("machine", {}).get("label"):
        return r["machine"]["label"]
    return path.parent.name if path.parent != root else "unlabelled"


def load(results_dir: Path) -> list[dict]:
    newest = {}
    for p in sorted(results_dir.rglob("*.json")):
        if any(part.startswith("archive") for part in p.relative_to(results_dir).parts):
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if "seeds" not in r or "data" not in r or r["data"].get("synthetic"):
            continue                                   # tuning files, synthetic smoke runs
        c = r["config"]
        key = (machine_of(p, r, results_dir), c["name"], c["model"], c["split"]["protocol"],
               c["split"].get("train_fraction", 1.0), json.dumps(c.get("model_params") or {}, sort_keys=True))
        if key not in newest or r["created_unix"] > newest[key]["created_unix"]:
            newest[key] = r
    rows = []
    for (machine, name, model, proto, frac, mp), r in sorted(newest.items()):
        seeds = r["seeds"]
        tr = [best_energy(s["train_energy"]) for s in seeds]
        inf = [best_energy(s["inference"]) for s in seeds]
        cpu = [s["train_energy"].get("cpu_seconds") for s in seeds]
        rows.append({
            "machine": machine, "name": name, "model": model, "protocol": proto, "train_fraction": frac,
            "model_params": json.loads(mp),
            "seeds": len(seeds), "accuracy": r["summary"]["accuracy_mean"], "accuracy_std": r["summary"]["accuracy_std"],
            "macro_f1": float(np.mean([s["macro_f1"] for s in seeds])),
            "train_kwh": float(np.mean([t[0] for t in tr])), "energy_method": tr[0][1],
            "train_kwh_codecarbon": float(np.mean([s["train_energy"]["kwh"] for s in seeds])),
            "train_seconds": float(np.mean([s["train_energy"]["seconds"] for s in seeds])),
            "train_cpu_seconds": float(np.mean(cpu)) if None not in cpu else None,
            "infer_kwh_per_1k": float(np.mean([i[0] for i in inf])),
            "infer_ms_per_clip": float(np.mean([s["inference"]["ms_per_item"] for s in seeds])),
            "params": seeds[0]["n_parameters"], "model_mb": seeds[0]["model_bytes"] / 1e6,
            "threads": r["config"].get("threads"), "cpu_model": r.get("machine", {}).get("cpu_model"),
            "run_id": r["run_id"],
        })
    return rows


def fold_rows(rows: list[dict]) -> list[dict]:
    """Collapse runs named fold0..foldK into one row per machine and model (mean, std across folds)."""
    out = []
    keys = sorted({(r["machine"], r["model"]) for r in rows if r["name"].startswith("fold")})
    for machine, model in keys:
        fs = [r for r in rows if (r["machine"], r["model"]) == (machine, model) and r["name"].startswith("fold")]
        acc = np.array([r["accuracy"] for r in fs])
        agg = {k: float(np.mean([r[k] for r in fs])) for k in
               ("macro_f1", "train_kwh", "train_kwh_codecarbon", "train_seconds", "infer_kwh_per_1k",
                "infer_ms_per_clip", "model_mb")}
        cpu = [r["train_cpu_seconds"] for r in fs]
        out.append({**fs[0], **agg, "name": f"cv{len(fs)}", "seeds": len(fs), "accuracy": float(acc.mean()),
                    "accuracy_std": float(acc.std()), "protocol": "signers_cv",
                    "train_cpu_seconds": float(np.mean(cpu)) if None not in cpu else None,
                    "run_id": ",".join(r["run_id"] for r in fs)})
    return out


def fmt(v, spec, missing="-"):
    return missing if v is None else format(v, spec)


def machine_table(rows: list[dict]) -> str:
    out = ["| Model | Protocol | Accuracy | Macro-F1 | Train energy (Wh) | Method | Train CPU-s | Train wall-s | "
           "Inference (mWh / 1k) | ms / clip | Size (MB) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    order = {p: i for i, p in enumerate(PROTOCOLS)}
    for r in sorted(rows, key=lambda r: (order.get(r["protocol"], 9), -r["accuracy"])):
        frac = "" if r["train_fraction"] == 1 else f" ({r['train_fraction']:.0%} data)"
        if r.get("model_params", {}).get("max_dim"):
            frac += f" (max {r['model_params']['max_dim']} dims)"
        out.append(f"| {LABELS.get(r['model'], r['model'])} | {PROTOCOLS.get(r['protocol'], r['protocol'])}{frac} | "
                   f"{r['accuracy']:.1%} ± {r['accuracy_std']:.1%} | {r['macro_f1']:.3f} | "
                   f"{r['train_kwh'] * 1000:.3f} | {r['energy_method']} | {fmt(r['train_cpu_seconds'], '.1f')} | "
                   f"{r['train_seconds']:.1f} | {r['infer_kwh_per_1k'] * 1e6:.3f} | "
                   f"{r['infer_ms_per_clip']:.3f} | {r['model_mb']:.2f} |")
    return "\n".join(out) + "\n"


def cross_machine_table(rows: list[dict]) -> str:
    pts = [r for r in rows if r["protocol"] == "signers" and r["name"] == "final"]
    machines = sorted({r["machine"] for r in pts})
    if len(machines) < 2:
        return ""
    head = "| Model | " + " | ".join(f"{m}: acc / CPU-s / Wh" for m in machines) + " |"
    out = [head, "| --- |" + " --- |" * len(machines)]
    for model in LABELS:
        cells = []
        for m in machines:
            r = next((r for r in pts if r["machine"] == m and r["model"] == model), None)
            cells.append("-" if r is None else
                         f"{r['accuracy']:.1%} / {fmt(r['train_cpu_seconds'], '.0f')} / "
                         f"{r['train_kwh'] * 1000:.3f} ({r['energy_method']})")
        if any(c != "-" for c in cells):
            out.append(f"| {LABELS[model]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def plot_energy(rows: list[dict], machine: str, path: Path) -> bool:
    pts = [r for r in rows if r["machine"] == machine and r["protocol"] == "signers" and r["name"] == "final"]
    if not pts:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for r in pts:
        c = COLORS.get(r["model"], "#555555")
        ax.errorbar(r["train_kwh"] * 1000, r["accuracy"] * 100, yerr=r["accuracy_std"] * 100,
                    fmt="o", color=c, ms=9, capsize=4)
        ax.annotate(LABELS.get(r["model"], r["model"]), (r["train_kwh"] * 1000, r["accuracy"] * 100),
                    textcoords="offset points", xytext=(10, -4), fontsize=10, color=c)
    methods = ", ".join(sorted({r["energy_method"] for r in pts}))
    ax.set_xscale("log")
    ax.set(xlabel=f"Training energy, Wh (log scale; {methods})", ylabel="Accuracy on unseen signers (%)",
           title=f"BdSLW60 on {machine}: accuracy vs training energy")
    ax.grid(True, which="both", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_cpu_seconds(rows: list[dict], path: Path) -> bool:
    pts = [r for r in rows if r["protocol"] == "signers" and r["name"] == "final" and r["train_cpu_seconds"]]
    machines = sorted({r["machine"] for r in pts})
    if not pts:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    for r in pts:
        mk = MARKERS[machines.index(r["machine"]) % len(MARKERS)]
        ax.errorbar(r["train_cpu_seconds"], r["accuracy"] * 100, yerr=r["accuracy_std"] * 100,
                    fmt=mk, color=COLORS.get(r["model"], "#555555"), ms=8, capsize=3)
    for model in LABELS:
        ms = [r for r in pts if r["model"] == model]
        if ms:
            r = max(ms, key=lambda r: r["train_cpu_seconds"])
            ax.annotate(LABELS[model], (r["train_cpu_seconds"], r["accuracy"] * 100), textcoords="offset points",
                        xytext=(10, -4), fontsize=10, color=COLORS[model])
    for i, m in enumerate(machines):
        ax.plot([], [], MARKERS[i % len(MARKERS)], color="#555555", label=m)
    ax.legend(title="machine", frameon=False, loc="lower right")
    ax.set_xscale("log")
    ax.set(xlabel="Training CPU-seconds (log scale)",
           ylabel="Accuracy on unseen signers (%)", title="BdSLW60: accuracy vs training compute")
    ax.grid(True, which="both", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")       # Windows consoles default to cp1252
    except AttributeError:
        pass
    results = Path(argv[0] if argv else "results")
    out = Path(argv[1] if len(argv) > 1 else "reports")
    out.mkdir(parents=True, exist_ok=True)
    rows = load(results)
    if not rows:
        print("no real-data results found")
        return 1
    rows = [r for r in rows if not r["name"].startswith("fold")] + fold_rows(rows)
    md = ["# BdSLW60 results\n",
          "Fixed test signers U2, U4, U13, U17: mean ± std over 3 seeds. 5-fold rotation: mean ± std across "
          "folds (every signer tested once, seed 0). Deep models: fixed 60-epoch cosine recipe. "
          "CPU-s = process CPU time summed over threads. Energy method: rapl = measured, cpu_time = CPU-s x "
          "rated W per thread, codecarbon = CodeCarbon estimate.\n"]
    for machine in sorted({r["machine"] for r in rows}):
        mrows = [r for r in rows if r["machine"] == machine]
        info = next((r for r in mrows if r["cpu_model"]), mrows[0])
        md.append(f"\n## {machine}\n\nCPU: {info['cpu_model'] or 'not recorded'}; "
                  f"threads: {info['threads'] if info['threads'] else 'library default'}.\n\n")
        md.append(machine_table(mrows))
        plot_energy(rows, machine, out / f"accuracy_vs_energy_{machine}.png")
    cross = cross_machine_table(rows)
    if cross:
        md.append("\n## Across machines (unseen signers)\n\n" + cross)
    plot_cpu_seconds(rows, out / "accuracy_vs_cpu_seconds.png")
    text = "".join(md)
    (out / "results.md").write_text(text, encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
