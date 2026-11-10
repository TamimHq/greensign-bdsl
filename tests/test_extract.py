import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="extraction tests need OpenCV (pip install -e .[extract])")

from greensign import extract, inventory
from greensign.data.schema import FEATURE_DIM, HOLISTIC_DIM, LEFT_SLICE, POSE_SLICE, RIGHT_SLICE


def P(x, y=0.0, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


class FakeLandmarker:
    """Encodes frame brightness and timestamp in the landmarks; drops the left hand on dark frames."""
    def __init__(self):
        self.timestamps = []

    def detect_for_video(self, image, ts):
        self.timestamps.append(ts)
        b = float(image.mean()) / 255.0
        return SimpleNamespace(
            pose_landmarks=[P(b, ts / 1000.0)] * 33,
            face_landmarks=[P(0.5)] * 478,              # Tasks API returns 478
            left_hand_landmarks=[P(b)] * 21 if b > 0.3 else [],
            right_hand_landmarks=[P(b)] * 21)

    def close(self):
        pass


def write_video(path, brightness, fps=25, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for b in brightness:
        w.write(np.full((size[1], size[0], 3), int(b), np.uint8))
    w.release()


@pytest.fixture
def video_tree(tmp_path):
    root = tmp_path / "videos"
    (root / "W1").mkdir(parents=True)
    (root / "W2").mkdir()
    write_video(root / "W1" / "W1_U1_T1.avi", [200] * 10 + [20] * 5)
    write_video(root / "W2" / "W2_U2_T1.avi", [150] * 8)
    (root / "W2" / "broken.mp4").write_bytes(b"not a video")
    (root / "W1" / "W1_U1.json").write_text(json.dumps({"W1_U1_T1": {"start": 2, "end": 12}}))
    return root


def test_result_to_row_layout_and_missing_parts():
    r = SimpleNamespace(pose_landmarks=[P(1, 2, 3)] * 33, face_landmarks=[P(9)] * 478,
                        left_hand_landmarks=[], right_hand_landmarks=[P(4, 5, 6)] * 21)
    row = extract.result_to_row(r)
    assert row.shape == (HOLISTIC_DIM,)
    np.testing.assert_array_equal(row[POSE_SLICE][:3], [1, 2, 3])
    assert np.all(row[LEFT_SLICE] == 0)
    np.testing.assert_array_equal(row[RIGHT_SLICE][-3:], [4, 5, 6])
    assert row[99] == 9 and row[1502 - 2] == 9        # face kept, truncated to 468 points


def test_result_to_row_handles_nothing_detected():
    r = SimpleNamespace(pose_landmarks=[], face_landmarks=[], left_hand_landmarks=[], right_hand_landmarks=[])
    assert not extract.result_to_row(r).any()


def test_extract_video_order_timestamps_and_stats(video_tree):
    fakes = []

    def make():
        fakes.append(FakeLandmarker())
        return fakes[-1]

    arr, info = extract.extract_video(video_tree / "W1" / "W1_U1_T1.avi", make, to_image=lambda x: x)
    assert arr.shape == (15, HOLISTIC_DIM) and info["frames"] == 15
    ts = fakes[0].timestamps
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert arr[0, 0] > arr[-1, 0]                       # bright frames first, in order
    assert info["left_missing_frac"] == pytest.approx(5 / 15)
    assert info["right_missing_frac"] == 0


def test_extract_tree_logs_errors_and_resumes(video_tree, tmp_path):
    out = tmp_path / "out"
    kw = dict(make_landmarker=FakeLandmarker, to_image=lambda x: x)
    c1 = extract.extract_tree(video_tree, out, **kw)
    assert c1["ok"] == 2 and c1["error"] == 1
    # OpenCV's FFmpeg can print to the same stream on Windows ("moov atom not found");
    # the manifest reader skips such lines, so the test does too.
    lines = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
             if line.startswith("{")]
    assert {r["status"] for r in lines} == {"ok", "error"}
    assert (out / "W1" / "W1_U1_T1.npy").exists()

    c2 = extract.extract_tree(video_tree, out, **kw)     # resume: only the broken one retried
    assert c2["skipped_already_done"] == 2 and c2["todo"] == 1 and c2["ok"] == 0


def test_resume_survives_truncated_manifest_line(video_tree, tmp_path):
    out = tmp_path / "out"
    extract.extract_tree(video_tree, out, make_landmarker=FakeLandmarker, to_image=lambda x: x)
    with (out / "manifest.jsonl").open("a") as f:
        f.write('{"video": "W9/half-writ')              # crash mid-write
    c = extract.extract_tree(video_tree, out, make_landmarker=FakeLandmarker, to_image=lambda x: x)
    assert c["skipped_already_done"] == 2


def test_missing_output_file_is_redone(video_tree, tmp_path):
    out = tmp_path / "out"
    extract.extract_tree(video_tree, out, make_landmarker=FakeLandmarker, to_image=lambda x: x)
    (out / "W2" / "W2_U2_T1.npy").unlink()
    c = extract.extract_tree(video_tree, out, make_landmarker=FakeLandmarker, to_image=lambda x: x)
    assert c["ok"] == 1


def test_pack_tree(video_tree, tmp_path):
    out = tmp_path / "out"
    extract.extract_tree(video_tree, out, make_landmarker=FakeLandmarker, to_image=lambda x: x)
    stats = extract.pack_tree(out, tmp_path / "packed.npz")
    assert stats == {"videos": 2, "frames": 23, "megabytes": stats["megabytes"]}
    z = np.load(tmp_path / "packed.npz")
    assert z["frames"].shape == (23, FEATURE_DIM) and z["frames"].dtype == np.float16
    raw = np.load(out / "W1" / "W1_U1_T1.npy")
    np.testing.assert_allclose(z["frames"][:15].astype(np.float32)[:, :99], raw[:, :99], atol=1e-3)
    assert json.loads(str(z["ids"])) == ["W1/W1_U1_T1", "W2/W2_U2_T1"]


def test_inventory_and_annotation_bundle(video_tree, tmp_path):
    inv = inventory.inventory(video_tree)
    assert inv["by_extension"][".avi"] == 2
    assert "W1/W1_U1.json" in inv["annotation_samples"]
    assert any(isinstance(v, dict) and v.get("frames") == 15 for v in inv["video_probe"])
    n = inventory.bundle_annotations(video_tree, tmp_path / "ann.zip")
    assert n == 1 and zipfile.ZipFile(tmp_path / "ann.zip").namelist() == ["W1/W1_U1.json"]


def test_missing_model_fails_fast(video_tree, tmp_path):
    with pytest.raises(FileNotFoundError, match="model file not found"):
        extract.extract_tree(video_tree, tmp_path / "out", model_path=str(tmp_path / "nope.task"))
    assert not (tmp_path / "out").exists()


def _three_videos(tmp_path):
    root = tmp_path / "v3"
    root.mkdir()
    for i, b in enumerate([200, 150, 100]):
        write_video(root / f"U{i + 1}W1F.mp4", [b] * (6 + i))
    return root


def test_two_machines_split_the_work_without_overlap(tmp_path):
    root = _three_videos(tmp_path)
    kw = dict(make_landmarker=FakeLandmarker, to_image=lambda x: x)
    a = extract.extract_tree(root, tmp_path / "colab", limit=1, **kw)              # forward
    b = extract.extract_tree(root, tmp_path / "kaggle", reverse=True, limit=1,
                             done_manifests=[tmp_path / "colab" / "manifest.jsonl"], **kw)
    done_a = {p.name for p in (tmp_path / "colab").rglob("*.npy")}
    done_b = {p.name for p in (tmp_path / "kaggle").rglob("*.npy")}
    assert done_a == {"U1W1F.npy"} and done_b == {"U3W1F.npy"}
    c = extract.extract_tree(root, tmp_path / "colab", done_manifests=[tmp_path / "kaggle" / "manifest.jsonl"], **kw)
    assert c["todo"] == 1 and c["skipped_done_elsewhere"] == 1 and a["ok"] == b["ok"] == c["ok"] == 1


def test_time_budget_stops_cleanly(tmp_path):
    root = _three_videos(tmp_path)
    c = extract.extract_tree(root, tmp_path / "o", max_hours=1e-9,
                             make_landmarker=FakeLandmarker, to_image=lambda x: x)
    assert c["stopped_on_time"] and c["ok"] == 1
    assert not list((tmp_path / "o").rglob("*.partial.npy"))


def test_merge_packed_dedupes_and_keeps_data(tmp_path):
    root = _three_videos(tmp_path)
    kw = dict(make_landmarker=FakeLandmarker, to_image=lambda x: x)
    extract.extract_tree(root, tmp_path / "a", limit=2, **kw)
    extract.extract_tree(root, tmp_path / "b", reverse=True, limit=2, **kw)     # overlaps on U2
    extract.pack_tree(tmp_path / "a", tmp_path / "a.npz")
    extract.pack_tree(tmp_path / "b", tmp_path / "b.npz")
    st = extract.merge_packed([tmp_path / "a.npz", tmp_path / "b.npz"], tmp_path / "all.npz")
    assert st["videos"] == 3 and st["duplicates_dropped"] == 1
    z = np.load(tmp_path / "all.npz")
    assert json.loads(str(z["ids"])) == ["U1W1F", "U2W1F", "U3W1F"]
    assert list(z["lengths"]) == [6, 7, 8] and z["frames"].dtype == np.float16
