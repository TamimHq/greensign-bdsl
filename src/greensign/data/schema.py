"""Data contract for landmark-based sign recognition.

Every sample is a float32 array of shape (T, F) plus metadata. Raw MediaPipe
Holistic frames have 1629 values per frame, laid out (as in the BdSLW60 code) as:

    pose   33 x 3  -> columns    0:99
    face  468 x 3  -> columns   99:1503
    left   21 x 3  -> columns 1503:1566
    right  21 x 3  -> columns 1566:1629

We keep pose + both hands (225 values = 75 points x xyz), the same subset the
BdSLW60 authors use. Missing hands are stored as all-zero rows by MediaPipe.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HOLISTIC_DIM = 1629
POSE_POINTS, FACE_POINTS, HAND_POINTS = 33, 468, 21
POSE_SLICE = slice(0, 99)
LEFT_SLICE = slice(1503, 1566)
RIGHT_SLICE = slice(1566, 1629)

N_POINTS = POSE_POINTS + 2 * HAND_POINTS  # 75
FEATURE_DIM = N_POINTS * 3                # 225

# Index ranges of each part inside the 75-point (pose, left, right) layout.
PART_POINTS = {
    "pose": range(0, POSE_POINTS),
    "left": range(POSE_POINTS, POSE_POINTS + HAND_POINTS),
    "right": range(POSE_POINTS + HAND_POINTS, N_POINTS),
}
# MediaPipe pose indices used for body-centred normalisation.
L_SHOULDER, R_SHOULDER = 11, 12
# Left/right pose landmark pairs (MediaPipe numbering), swapped when mirroring.
POSE_MIRROR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                     (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))


@dataclass
class Sample:
    x: np.ndarray            # (T, F) float32
    label: str               # sign word id, e.g. "W12"
    signer: str              # signer id, used for leave-signers-out splits
    sample_id: str           # unique and stable across runs
    meta: dict = field(default_factory=dict)


class DataContractError(ValueError):
    """Raised when data does not match what the pipeline expects."""


def select_pose_hands(frames: np.ndarray) -> np.ndarray:
    """Reduce (T, 1629) holistic frames to (T, 225) pose + hands; pass 225 through."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2:
        raise DataContractError(f"expected 2-D (T, F) frames, got shape {frames.shape}")
    if frames.shape[1] == FEATURE_DIM:
        return frames
    if frames.shape[1] != HOLISTIC_DIM:
        raise DataContractError(
            f"expected {HOLISTIC_DIM} or {FEATURE_DIM} values per frame, got {frames.shape[1]}")
    return np.concatenate(
        [frames[:, POSE_SLICE], frames[:, LEFT_SLICE], frames[:, RIGHT_SLICE]], axis=1)


def validate_sample(s: Sample, min_frames: int = 4) -> None:
    x = s.x
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
        raise DataContractError(f"{s.sample_id}: shape {x.shape}, expected (T, {FEATURE_DIM})")
    if x.shape[0] < min_frames:
        raise DataContractError(f"{s.sample_id}: only {x.shape[0]} frames (< {min_frames})")
    if not np.isfinite(x).all():
        raise DataContractError(f"{s.sample_id}: contains NaN or inf")
    if not s.label or not s.signer:
        raise DataContractError(f"{s.sample_id}: missing label or signer id")
