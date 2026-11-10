"""Structured synthetic sign data for testing the pipeline before real data arrives.

Not random noise: each class is a template motion of the hands relative to the
body, and each signer distorts it the way real signers do (position, scale,
speed, small personal offsets), with sensor noise and dropped hand frames.
This lets tests check that normalisation removes signer effects, that
leave-signers-out is harder than random splits, and that models can learn.
Results on this data say nothing about real BdSL accuracy.
"""
from __future__ import annotations

import numpy as np

from .schema import (HAND_POINTS, L_SHOULDER, N_POINTS, PART_POINTS, POSE_MIRROR_PAIRS, POSE_POINTS,
                     R_SHOULDER, Sample)


def make_dataset(n_classes: int = 8, n_signers: int = 6, reps: int = 5,
                 seed: int = 0, missing_hand_prob: float = 0.05,
                 noise: float = 0.01, style: float = 0.015,
                 left_handed: int = 0) -> list[Sample]:
    """`left_handed`: how many signers sign with the left hand (a mirror image).

    Signs are one-handed: the dominant hand moves, the other is out of view
    (zeros), as in most BdSLW60 clips. Names follow the clips dataset,
    e.g. "g3/U2W3F_trial_1_R".
    """
    rng = np.random.default_rng(seed)
    base_pose = rng.normal(0, 0.05, (POSE_POINTS, 3))
    base_pose[0, 0] = 0.0
    for a, b in POSE_MIRROR_PAIRS:                      # a left-right symmetric body
        base_pose[b] = base_pose[a] * np.array([-1.0, 1.0, 1.0])
    base_pose[L_SHOULDER] = [0.15, 0.0, 0.0]
    base_pose[R_SHOULDER] = [-0.15, 0.0, 0.0]
    hand_shape = rng.normal(0, 0.03, (HAND_POINTS, 3))
    classes = [dict(freq=rng.uniform(0.5, 2.5), phase=rng.uniform(0, 2 * np.pi),
                    amp=rng.uniform(0.05, 0.2, 3), centre=rng.normal(0, 0.1, 3),
                    shape=rng.normal(0, 0.02, (HAND_POINTS, 3)))
               for _ in range(n_classes)]
    signers = [dict(shift=rng.normal(0.5, 0.1, 3), scale=rng.uniform(0.7, 1.4),
                    speed=rng.uniform(0.8, 1.25), style=rng.normal(0, style, (N_POINTS, 3)))
               for _ in range(n_signers)]

    lefties = set(range(n_signers - left_handed, n_signers))
    out = []
    for c, cls in enumerate(classes):
        for s, sg in enumerate(signers):
            hand = "L" if s in lefties else "R"
            for r in range(reps):
                T = int(rng.integers(40, 90))
                t = np.linspace(0, 1, T) * sg["speed"]
                pts = np.zeros((T, N_POINTS, 3))
                pts[:, :POSE_POINTS] = base_pose
                traj = cls["centre"] + cls["amp"] * np.sin(2 * np.pi * cls["freq"] * t[:, None] + cls["phase"])
                shape = hand_shape + cls["shape"]
                if hand == "L":                               # mirror image of a right-handed sign
                    traj = traj * np.array([-1.0, 1.0, 1.0])
                    shape = shape * np.array([-1.0, 1.0, 1.0])
                pts[:, list(PART_POINTS["right" if hand == "R" else "left"])] = traj[:, None, :] + shape
                pts += sg["style"]
                off = list(PART_POINTS["left" if hand == "R" else "right"])
                pts = pts * sg["scale"] + sg["shift"]
                pts += rng.normal(0, noise, pts.shape)
                pts[:, off] = 0.0                             # non-dominant hand out of view
                drop = rng.random(T) < missing_hand_prob
                on = list(PART_POINTS["right" if hand == "R" else "left"])
                pts[np.ix_(drop, on, range(3))] = 0.0
                sid = f"g{c + 1}/U{s + 1}W{c + 1}F_trial_{r + 1}_{hand}"
                out.append(Sample(pts.reshape(T, -1).astype(np.float32), f"W{c + 1}", f"U{s + 1}", sid,
                                  {"synthetic": True, "hand": hand, "gloss": f"g{c + 1}", "trial": r + 1}))
    return out
