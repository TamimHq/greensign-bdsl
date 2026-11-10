"""Describe an unfamiliar dataset folder before trusting any assumption about it.

Reports file types, folder layout, example file names, the structure of
annotation files (json/txt/csv) and basic video properties, and bundles all
small annotation files into one zip so they can be inspected elsewhere.
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .extract import VIDEO_EXTS

ANNOTATION_EXTS = {".json", ".txt", ".csv", ".tsv", ".xlsx", ".md"}


def _json_shape(obj, depth: int = 0):
    """A compact description of a JSON value's structure, with one example leaf."""
    if depth > 4:
        return "..."
    if isinstance(obj, dict):
        keys = list(obj)[:8]
        return {k: _json_shape(obj[k], depth + 1) for k in keys} | (
            {"...": f"{len(obj) - 8} more keys"} if len(obj) > 8 else {})
    if isinstance(obj, list):
        return [f"list[{len(obj)}]", _json_shape(obj[0], depth + 1)] if obj else ["list[0]"]
    return repr(obj)[:60]


def inventory(root: str | Path, n_examples: int = 8, n_video_probe: int = 20) -> dict:
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file()]
    by_ext = Counter(p.suffix.lower() or "<none>" for p in files)
    by_dir = defaultdict(list)
    for p in files:
        by_dir[p.parent.relative_to(root).as_posix()].append(p.name)

    annotations = {}
    for p in sorted(f for f in files if f.suffix.lower() in ANNOTATION_EXTS)[:30]:
        rel = p.relative_to(root).as_posix()
        try:
            if p.suffix.lower() == ".json":
                annotations[rel] = _json_shape(json.loads(p.read_text(encoding="utf-8", errors="replace")))
            elif p.suffix.lower() != ".xlsx":
                annotations[rel] = p.read_text(encoding="utf-8", errors="replace").splitlines()[:6]
        except Exception as e:  # noqa: BLE001
            annotations[rel] = f"unreadable: {e}"

    videos = sorted(f for f in files if f.suffix.lower() in VIDEO_EXTS)
    probe = []
    try:
        import cv2
        step = max(1, len(videos) // n_video_probe)
        for p in videos[::step][:n_video_probe]:
            cap = cv2.VideoCapture(str(p))
            n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
            probe.append({"file": p.relative_to(root).as_posix(), "frames": int(n), "fps": round(fps, 2),
                          "size": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
                          "seconds": round(n / fps, 1) if fps else None})
            cap.release()
    except ImportError:
        probe = ["opencv not installed"]

    return {
        "root": str(root), "n_files": len(files), "by_extension": dict(by_ext.most_common()),
        "n_folders": len(by_dir),
        "folders": {d: {"n_files": len(v), "examples": sorted(v)[:n_examples]}
                    for d, v in sorted(by_dir.items())[:40]},
        "annotation_samples": annotations,
        "video_probe": probe,
        "total_gb": round(sum(p.stat().st_size for p in files) / 1e9, 2),
    }


def bundle_annotations(root: str | Path, zip_path: str | Path, max_mb: float = 50) -> int:
    root = Path(root)
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in ANNOTATION_EXTS and p.stat().st_size < max_mb * 1e6:
                z.write(p, p.relative_to(root).as_posix())
                n += 1
    return n
