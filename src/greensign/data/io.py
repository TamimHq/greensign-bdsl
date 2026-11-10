"""Load and save landmark datasets.

Two on-disk formats:
  * A folder tree of per-clip .npy files, each (T, 1629) or (T, 225). Label and
    signer are parsed from the file name with a regex, so the loader adapts to
    the BdSLW60 naming once we have confirmed it on the real files.
  * A single packed .npz (our cache), written by `save_packed` after extraction.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .schema import DataContractError, Sample, select_pose_hands, validate_sample

DEFAULT_NAME_PATTERN = r"^(?P<label>W\d+)_(?P<signer>[A-Za-z]*\d+)"


def load_npy_tree(root: str | Path, name_pattern: str = DEFAULT_NAME_PATTERN,
                  strict: bool = True) -> tuple[list[Sample], list[str]]:
    """Read every .npy under `root`. Returns samples and a list of skipped-file reasons."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"data folder not found: {root}")
    rx = re.compile(name_pattern)
    samples, skipped = [], []
    for path in sorted(root.rglob("*.npy")):
        m = rx.match(path.stem)
        if not m:
            skipped.append(f"{path}: name does not match {name_pattern!r}")
            continue
        try:
            x = select_pose_hands(np.load(path, allow_pickle=False))
            s = Sample(x, m["label"], m["signer"], str(path.relative_to(root).with_suffix("")))
            validate_sample(s)
        except (DataContractError, ValueError) as e:
            skipped.append(f"{path}: {e}")
            continue
        samples.append(s)
    if strict and skipped and not samples:
        raise DataContractError("no usable files; first problems:\n" + "\n".join(skipped[:5]))
    return samples, skipped


def save_packed(samples: list[Sample], path: str | Path) -> None:
    lengths = np.array([s.x.shape[0] for s in samples], dtype=np.int64)
    flat = np.concatenate([s.x for s in samples]).astype(np.float32)
    meta = [{"label": s.label, "signer": s.signer, "id": s.sample_id, "meta": s.meta}
            for s in samples]
    np.savez_compressed(path, frames=flat, lengths=lengths, meta=np.array(json.dumps(meta)))


def load_packed(path: str | Path) -> list[Sample]:
    with np.load(path, allow_pickle=False) as z:
        flat, lengths = z["frames"], z["lengths"]
        meta = json.loads(str(z["meta"]))
    if len(meta) != len(lengths) or lengths.sum() != flat.shape[0]:
        raise DataContractError(f"{path}: packed file is inconsistent (corrupt or truncated)")
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    out = []
    for i, m in enumerate(meta):
        s = Sample(flat[offsets[i]:offsets[i + 1]], m["label"], m["signer"], m["id"], m.get("meta", {}))
        validate_sample(s)
        out.append(s)
    return out


# BdSLW60 clip names, e.g. "ac/U5W215F_trial_5_R": signer U5, word W215, front view,
# repetition 5, signed with the right hand. The folder is kept as the gloss.
# A few clips carry a recording-session number: "U1W357F_1_trial_0_L".
CLIP_NAME_PATTERN = (r"^(?P<signer>U\d+)(?P<label>W\d+)(?P<view>[A-Za-z]{0,2})(?:_(?P<session>\d+))?"
                     r"(?:_trial_(?P<trial>\d+))?(?:_(?P<hand>[LRlr]))?$")


def parse_clip_id(video_id: str, pattern: str = CLIP_NAME_PATTERN) -> dict | None:
    """Parse an extracted video id ("folder/name"); None if the name does not match."""
    folder, _, name = video_id.rpartition("/")
    m = re.match(pattern, name)
    if not m:
        return None
    d = {k: v for k, v in m.groupdict().items() if v}
    if "hand" in d:
        d["hand"] = d["hand"].upper()
    for k in ("trial", "session"):
        if k in d:
            d[k] = int(d[k])
    d["gloss"] = folder.rsplit("/", 1)[-1] if folder else ""
    return d


def load_extracted(path: str | Path, pattern: str = CLIP_NAME_PATTERN,
                   min_frames: int = 4) -> tuple[list[Sample], list[str]]:
    """Read a file written by extract.pack_tree/merge_packed into labelled samples.

    Returns the samples and a list of skipped ids with the reason, so nothing is
    dropped silently.
    """
    with np.load(path, allow_pickle=False) as z:
        flat, lengths, ids = z["frames"], z["lengths"], json.loads(str(z["ids"]))
    if len(ids) != len(lengths) or lengths.sum() != flat.shape[0]:
        raise DataContractError(f"{path}: packed file is inconsistent (corrupt or truncated)")
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    samples, skipped = [], []
    for i, vid in enumerate(ids):
        info = parse_clip_id(vid, pattern)
        if info is None:
            skipped.append(f"{vid}: name does not match the clip pattern")
            continue
        x = flat[offsets[i]:offsets[i + 1]].astype(np.float32)
        s = Sample(select_pose_hands(x), info.pop("label"), info.pop("signer"), vid, info)
        try:
            validate_sample(s, min_frames=min_frames)
        except DataContractError as e:
            skipped.append(str(e))
            continue
        samples.append(s)
    if not samples:
        raise DataContractError(f"{path}: no usable clips; first problems: {skipped[:3]}")
    return samples, skipped
