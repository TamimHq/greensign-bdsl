"""Data quality report: what is in the dataset, and which clips look broken.

Checked before any model is trained, so a bad extraction or an unbalanced
split shows up as a number here rather than as a mysterious accuracy later.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .schema import Sample

_HAND_COLS = {"left": slice(99, 162), "right": slice(162, 225)}


def _present(x: np.ndarray, part: str) -> np.ndarray:
    return np.abs(x[:, _HAND_COLS[part]]).sum(axis=1) > 0


def clip_stats(s: Sample) -> dict:
    hand = s.meta.get("hand", "R")
    dom, other = ("right", "left") if hand == "R" else ("left", "right")
    pose_ok = np.abs(s.x[:, :99]).sum(axis=1) > 0
    return {"id": s.sample_id, "label": s.label, "signer": s.signer, "hand": hand,
            "frames": int(s.x.shape[0]),
            "dominant_present": float(_present(s.x, dom).mean()),
            "other_present": float(_present(s.x, other).mean()),
            "pose_present": float(pose_ok.mean())}


def report(samples: list[Sample], min_frames: int = 8, min_dominant: float = 0.5) -> dict:
    stats = [clip_stats(s) for s in samples]
    per_class = Counter(s.label for s in samples)
    per_signer = Counter(s.signer for s in samples)
    hands = defaultdict(Counter)
    for st in stats:
        hands[st["signer"]][st["hand"]] += 1
    frames = np.array([st["frames"] for st in stats])
    dom = np.array([st["dominant_present"] for st in stats])
    flagged = [st for st in stats if st["frames"] < min_frames or st["dominant_present"] < min_dominant
               or st["pose_present"] < 0.5]
    by_signer_dom = {sg: float(np.mean([st["dominant_present"] for st in stats if st["signer"] == sg]))
                     for sg in sorted(per_signer, key=lambda x: (len(x), x))}
    ids = Counter(s.sample_id for s in samples)
    return {
        "n_clips": len(samples), "n_classes": len(per_class), "n_signers": len(per_signer),
        "clips_per_class": {"min": min(per_class.values()), "max": max(per_class.values()),
                            "median": float(np.median(list(per_class.values())))},
        "clips_per_signer": dict(sorted(per_signer.items(), key=lambda x: (len(x[0]), x[0]))),
        "hand_by_signer": {k: dict(v) for k, v in sorted(hands.items(), key=lambda x: (len(x[0]), x[0]))},
        "frames": {"min": int(frames.min()), "median": float(np.median(frames)),
                   "p95": float(np.percentile(frames, 95)), "max": int(frames.max())},
        "dominant_hand_present": {"mean": float(dom.mean()),
                                  "share_of_clips_below_threshold": float((dom < min_dominant).mean()),
                                  "by_signer": by_signer_dom},
        "duplicate_ids": [k for k, v in ids.items() if v > 1],
        "flagged": {"count": len(flagged), "rule": f"frames < {min_frames}, dominant hand in < "
                    f"{min_dominant:.0%} of frames, or pose in < 50% of frames",
                    "examples": flagged[:25]},
        "per_clip": stats,
    }


def to_markdown(r: dict) -> str:
    lines = [
        "# BdSLW60 data quality report", "",
        f"- **{r['n_clips']} clips**, {r['n_classes']} classes, {r['n_signers']} signers",
        f"- Clips per class: {r['clips_per_class']['min']} to {r['clips_per_class']['max']} "
        f"(median {r['clips_per_class']['median']:.0f})",
        f"- Frames per clip: median {r['frames']['median']:.0f}, 95th percentile {r['frames']['p95']:.0f}, "
        f"range {r['frames']['min']} to {r['frames']['max']}",
        f"- Signing hand detected in {r['dominant_hand_present']['mean']:.0%} of frames on average; "
        f"{r['dominant_hand_present']['share_of_clips_below_threshold']:.1%} of clips below 50%",
        f"- Flagged clips: {r['flagged']['count']} ({r['flagged']['rule']})",
        f"- Duplicate ids: {len(r['duplicate_ids'])}", "",
        "| Signer | Clips | Right-handed | Left-handed | Signing hand detected |",
        "| --- | --- | --- | --- | --- |",
    ]
    for sg, n in r["clips_per_signer"].items():
        h = r["hand_by_signer"].get(sg, {})
        lines.append(f"| {sg} | {n} | {h.get('R', 0)} | {h.get('L', 0)} | "
                     f"{r['dominant_hand_present']['by_signer'][sg]:.0%} |")
    return "\n".join(lines) + "\n"
