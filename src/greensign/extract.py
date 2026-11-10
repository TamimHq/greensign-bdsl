"""Landmark extraction from videos with MediaPipe's HolisticLandmarker (Tasks API).

Built for long, interruptible runs on Colab:
  * one .npy per video, written atomically (temp file, then rename);
  * a manifest.jsonl line per video (ok / error, frame counts, missing-hand rates);
  * re-running skips videos already done, so a disconnected session resumes;
  * a broken video is logged and skipped, never fatal.

Output rows use the BdSLW60 holistic layout (see data/schema.py), so the
authors' code and ours read the same files. MediaPipe is imported lazily: the
extraction logic is tested with a fake landmarker, no model file needed.

MediaPipe 1.x removed the legacy `mp.solutions.holistic`; the Tasks API's face
mesh has 478 points (468 + iris). We keep the first 468 so the 1629 layout holds.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .data.schema import FACE_POINTS, HAND_POINTS, HOLISTIC_DIM, POSE_POINTS, select_pose_hands

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
             "holistic_landmarker/float16/latest/holistic_landmarker.task")

_PARTS = (("pose_landmarks", POSE_POINTS), ("face_landmarks", FACE_POINTS),
          ("left_hand_landmarks", HAND_POINTS), ("right_hand_landmarks", HAND_POINTS))


def result_to_row(result) -> np.ndarray:
    """One HolisticLandmarkerResult -> (1629,) float32; absent parts are zeros."""
    row = np.zeros(HOLISTIC_DIM, np.float32)
    col = 0
    for attr, n in _PARTS:
        pts = getattr(result, attr, None) or []
        if len(pts) >= n:
            row[col:col + 3 * n] = np.array([(p.x, p.y, p.z) for p in pts[:n]], np.float32).ravel()
        col += 3 * n
    return row


def mediapipe_factory(model_path: str, min_conf: float = 0.5) -> Callable[[], object]:
    """Returns a function creating a fresh VIDEO-mode landmarker (one per video)."""
    def make():
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=min_conf, min_pose_landmarks_confidence=min_conf,
            min_hand_landmarks_confidence=min_conf)
        return vision.HolisticLandmarker.create_from_options(opts)
    return make


def _to_mp_image(rgb: np.ndarray):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def extract_video(path: str | Path, make_landmarker: Callable[[], object],
                  to_image: Callable = _to_mp_image) -> tuple[np.ndarray, dict]:
    """Return (T, 1629) landmarks and video info. Raises on unreadable video."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0
    info = {"fps": float(fps), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    rows, last_ts = [], -1
    landmarker = make_landmarker()
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = max(int(round(i * 1000.0 / fps)), last_ts + 1)   # must strictly increase
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rows.append(result_to_row(landmarker.detect_for_video(to_image(rgb), ts)))
            i += 1
    finally:
        cap.release()
        close = getattr(landmarker, "close", None)
        if close:
            close()
    if not rows:
        raise IOError("video has no readable frames")
    arr = np.stack(rows)
    x = select_pose_hands(arr)
    info.update(frames=len(rows),
                pose_missing_frac=float((np.abs(x[:, :99]).sum(1) == 0).mean()),
                left_missing_frac=float((np.abs(x[:, 99:162]).sum(1) == 0).mean()),
                right_missing_frac=float((np.abs(x[:, 162:]).sum(1) == 0).mean()))
    return arr, info


def find_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.is_file())


def _done_set(manifest: Path) -> set[str]:
    done = set()
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue                       # a half-written last line after a crash
            if rec.get("status") == "ok":
                done.add(rec["video"])
    return done


@dataclass
class _Job:
    video: str
    src: str
    dst: str


def _run_job(job: _Job, make_landmarker, to_image) -> dict:
    t0 = time.time()
    try:
        arr, info = extract_video(job.src, make_landmarker, to_image)
        dst = Path(job.dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".partial.npy")
        np.save(tmp, arr)
        os.replace(tmp, dst)
        return {"video": job.video, "status": "ok", "seconds": round(time.time() - t0, 2), **info}
    except Exception as e:  # noqa: BLE001 - logged, run continues
        return {"video": job.video, "status": "error", "error": f"{type(e).__name__}: {e}",
                "seconds": round(time.time() - t0, 2)}


_WORKER = {}


def _init_worker(model_path: str):
    _WORKER["make"] = mediapipe_factory(model_path)


def _worker_job(job: _Job) -> dict:
    return _run_job(job, _WORKER["make"], _to_mp_image)


def extract_tree(video_root: str | Path, out_root: str | Path, *,
                 model_path: str | None = None, make_landmarker=None, to_image=_to_mp_image,
                 workers: int = 1, limit: int | None = None, reverse: bool = False,
                 max_hours: float | None = None, done_manifests: Iterable[str | Path] = (),
                 progress: Callable[[int, int, dict], None] | None = None) -> dict:
    """Extract every video under `video_root` into `out_root`, resuming past runs.

    Two machines can share one dataset: one runs forward, the other with
    `reverse=True`, and each passes the other's manifest in `done_manifests`
    (when available) to skip what the other already finished. `max_hours` stops
    cleanly before a platform's session limit; finished videos are kept.
    """
    video_root, out_root = Path(video_root), Path(out_root)
    if not video_root.is_dir():
        raise FileNotFoundError(f"video folder not found: {video_root}")
    if make_landmarker is None:
        if not model_path or not Path(model_path).is_file():
            raise FileNotFoundError(f"model file not found: {model_path} (download from {MODEL_URL})")
        # Fail fast: a bad model or MediaPipe install should stop the run, not error every video.
        probe = mediapipe_factory(model_path)()
        getattr(probe, "close", lambda: None)()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "manifest.jsonl"
    done = _done_set(manifest)
    done_elsewhere = set()
    for m in done_manifests:
        done_elsewhere |= _done_set(Path(m))
    jobs, n_elsewhere = [], 0
    for p in find_videos(video_root):
        rel = p.relative_to(video_root).as_posix()
        dst = out_root / Path(rel).with_suffix(".npy")
        if rel in done and dst.exists():
            continue
        if rel in done_elsewhere:
            n_elsewhere += 1
            continue
        jobs.append(_Job(rel, str(p), str(dst)))
    if reverse:
        jobs.reverse()
    if limit is not None:
        jobs = jobs[:limit]

    counts = {"ok": 0, "error": 0, "skipped_already_done": len(done),
              "skipped_done_elsewhere": n_elsewhere, "todo": len(jobs), "stopped_on_time": False}
    deadline = time.time() + max_hours * 3600 if max_hours else None
    if workers > 1 and model_path:
        from multiprocessing import get_context
        pool = get_context("spawn").Pool(workers, _init_worker, (model_path,))
        results: Iterable[dict] = pool.imap_unordered(_worker_job, jobs, chunksize=1)
    else:
        if make_landmarker is None:
            if not model_path:
                raise ValueError("give model_path or make_landmarker")
            make_landmarker = mediapipe_factory(model_path)
        pool = None
        results = (_run_job(j, make_landmarker, to_image) for j in jobs)
    try:
        with manifest.open("a", encoding="utf-8") as f:
            for i, rec in enumerate(results, 1):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                counts[rec["status"]] += 1
                if progress:
                    progress(i, len(jobs), rec)
                if deadline and time.time() > deadline and i < len(jobs):
                    counts["stopped_on_time"] = True
                    break
    finally:
        if pool is not None:
            if counts["stopped_on_time"]:
                pool.terminate()      # in-flight videos are dropped; their files were never renamed in
            else:
                pool.close()
            pool.join()
    return counts


def pack_tree(out_root: str | Path, packed_path: str | Path, dtype: str = "float16") -> dict:
    """Bundle every extracted video into one compressed .npz (pose + hands only).

    float16 halves the file; normalised image coordinates keep ~0.0005 precision
    (about half a pixel at 1080p). Readers cast back to float32.
    """
    out_root = Path(out_root)
    files = sorted(p for p in out_root.rglob("*.npy") if not p.name.endswith(".partial.npy"))
    if not files:
        raise FileNotFoundError(f"no extracted .npy files under {out_root}")
    arrays = [select_pose_hands(np.load(p)) for p in files]
    ids = [p.relative_to(out_root).with_suffix("").as_posix() for p in files]
    lengths = np.array([a.shape[0] for a in arrays], np.int64)
    frames = np.concatenate(arrays)
    if dtype == "float16" and np.abs(frames).max() > 6e4:
        raise ValueError("values too large for float16; use dtype='float32'")
    np.savez_compressed(packed_path, frames=frames.astype(dtype),
                        lengths=lengths, ids=np.array(json.dumps(ids)), dtype=np.array(dtype))
    return {"videos": len(files), "frames": int(lengths.sum()),
            "megabytes": round(Path(packed_path).stat().st_size / 1e6, 1)}


def merge_packed(paths: Iterable[str | Path], out_path: str | Path) -> dict:
    """Combine packed files from several machines; a video in more than one keeps its first copy."""
    frames, lengths, ids, seen, dups = [], [], [], set(), 0
    dtype = None
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            f, ln, vid = z["frames"], z["lengths"], json.loads(str(z["ids"]))
            if len(vid) != len(ln) or ln.sum() != f.shape[0]:
                raise ValueError(f"{path}: inconsistent packed file")
            dtype = dtype or str(z["dtype"]) if "dtype" in z else dtype or "float32"
        off = np.concatenate([[0], np.cumsum(ln)])
        for i, v in enumerate(vid):
            if v in seen:
                dups += 1
                continue
            seen.add(v)
            ids.append(v)
            lengths.append(ln[i])
            frames.append(f[off[i]:off[i + 1]])
    if not ids:
        raise ValueError("nothing to merge")
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    np.savez_compressed(out_path, frames=np.concatenate([frames[i] for i in order]).astype(dtype),
                        lengths=np.array([lengths[i] for i in order], np.int64),
                        ids=np.array(json.dumps([ids[i] for i in order])), dtype=np.array(dtype))
    return {"videos": len(ids), "duplicates_dropped": dups,
            "megabytes": round(Path(out_path).stat().st_size / 1e6, 1)}
