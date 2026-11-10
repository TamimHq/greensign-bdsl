"""Usage: python scripts/data_report.py EXTRACTED.npz [OUT_DIR]

Writes quality.json, quality.md and quality.png (clips per class, frames per
clip, signing-hand detection by signer) for an extracted landmark file.
Use --synthetic instead of a path to try it without real data.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from greensign.data import io, quality, synthetic  # noqa: E402


def plot(r: dict, path: Path) -> None:
    clips = r["per_clip"]
    per_class = {}
    for c in clips:
        per_class[c["label"]] = per_class.get(c["label"], 0) + 1
    signers = list(r["clips_per_signer"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)

    counts = sorted(per_class.values())
    ax[0].bar(range(len(counts)), counts, color="#4C72B0", width=0.9)
    ax[0].set(title=f"Clips per class ({len(counts)} classes, sorted)", xlabel="class", ylabel="clips")
    ax[0].set_xticks([])

    frames = [c["frames"] for c in clips]
    ax[1].hist(frames, bins=40, color="#4C72B0")
    ax[1].axvline(np.median(frames), color="#C44E52", ls="--", label=f"median {np.median(frames):.0f}")
    ax[1].set(title="Frames per clip", xlabel="frames", ylabel="clips")
    ax[1].legend(frameon=False)

    det = [r["dominant_hand_present"]["by_signer"][s] for s in signers]
    left = [r["hand_by_signer"][s].get("L", 0) / r["clips_per_signer"][s] for s in signers]
    xs = np.arange(len(signers))
    ax[2].bar(xs, det, color="#4C72B0", label="signing hand detected")
    ax[2].scatter(xs, left, color="#DD8452", zorder=3, label="share of left-handed clips")
    ax[2].set(title="By signer", ylim=(0, 1.05), ylabel="fraction")
    ax[2].set_xticks(xs, signers, rotation=60, fontsize=8)
    ax[2].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8)
    ax[2].set_title("By signer", pad=26)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    out = Path(argv[1] if len(argv) > 1 else "reports")
    out.mkdir(parents=True, exist_ok=True)
    if argv[0] == "--synthetic":
        samples, skipped = synthetic.make_dataset(n_classes=20, n_signers=8, reps=5, left_handed=2), []
    else:
        samples, skipped = io.load_extracted(argv[0])
    r = quality.report(samples)
    r["skipped"] = {"count": len(skipped), "examples": skipped[:50]}
    (out / "quality.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = quality.to_markdown(r)
    if skipped:
        md += f"\n**Skipped while loading:** {len(skipped)}, e.g. `{skipped[0]}`\n"
    (out / "quality.md").write_text(md, encoding="utf-8")
    plot(r, out / "quality.png")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
