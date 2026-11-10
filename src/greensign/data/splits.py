"""Leakage-safe splits.

Three protocols:
  * "random":     stratified by label; a signer may appear in train and test.
                  On BdSLW60 this leaks: repetitions from the same recording land
                  on both sides, and accuracy is inflated by about 27 points.
  * "recordings": whole recordings (signer + word + session) are held out; signers
                  may appear on both sides, but no repetition has a twin in training.
  * "signers":    leave-signers-out; test signers never appear in training. This is
                  the honest test of whether a model generalises to new people.

Every split is checked by `assert_no_leakage` before it is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from .schema import Sample


@dataclass(frozen=True)
class Split:
    train: np.ndarray   # indices into the sample list
    test: np.ndarray
    protocol: str
    test_signers: tuple[str, ...] = ()


class LeakageError(AssertionError):
    pass


def random_split(samples: list[Sample], test_size: float, seed: int) -> Split:
    y = np.array([s.label for s in samples])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(sss.split(np.zeros(len(y)), y))
    return Split(np.sort(tr), np.sort(te), "random")


def recording_id(s: Sample) -> str:
    return f"{s.signer}|{s.label}|{s.meta.get('session', 0)}"


def recording_split(samples: list[Sample], test_size: float, seed: int) -> Split:
    groups = np.array([recording_id(s) for s in samples])
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(np.zeros(len(samples)), groups=groups))
    return Split(np.sort(tr), np.sort(te), "recordings")


def signer_split(samples: list[Sample], test_signers: list[str] | None,
                 n_test_signers: int, seed: int) -> Split:
    signers = sorted({s.signer for s in samples})
    if test_signers is None:
        if n_test_signers >= len(signers):
            raise ValueError(f"need more than {n_test_signers} signers, found {len(signers)}")
        rng = np.random.default_rng(seed)
        test_signers = sorted(rng.choice(signers, size=n_test_signers, replace=False).tolist())
    unknown = set(test_signers) - set(signers)
    if unknown:
        raise ValueError(f"test signers not in data: {sorted(unknown)}")
    is_test = np.array([s.signer in test_signers for s in samples])
    return Split(np.flatnonzero(~is_test), np.flatnonzero(is_test), "signers",
                 tuple(test_signers))


def subsample_train(split: Split, samples: list[Sample], fraction: float, seed: int) -> Split:
    """Keep `fraction` of training samples per class (at least one), for data-size sweeps."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return split
    rng = np.random.default_rng(seed)
    labels = np.array([samples[i].label for i in split.train])
    keep = []
    for lab in np.unique(labels):
        idx = split.train[labels == lab]
        k = max(1, int(round(fraction * len(idx))))
        keep.extend(rng.choice(idx, size=k, replace=False))
    return Split(np.sort(np.array(keep)), split.test, split.protocol, split.test_signers)


def assert_no_leakage(split: Split, samples: list[Sample]) -> None:
    tr, te = set(split.train.tolist()), set(split.test.tolist())
    if tr & te:
        raise LeakageError(f"{len(tr & te)} samples in both train and test")
    ids_tr = {samples[i].sample_id for i in tr}
    ids_te = {samples[i].sample_id for i in te}
    if ids_tr & ids_te:
        raise LeakageError("duplicate sample_id across train and test")
    if split.protocol == "recordings":
        r_tr = {recording_id(samples[i]) for i in tr}
        r_te = {recording_id(samples[i]) for i in te}
        if r_tr & r_te:
            raise LeakageError(f"{len(r_tr & r_te)} recordings in both train and test")
    if split.protocol == "signers":
        s_tr = {samples[i].signer for i in tr}
        s_te = {samples[i].signer for i in te}
        if s_tr & s_te:
            raise LeakageError(f"signers in both train and test: {sorted(s_tr & s_te)}")
    test_labels = {samples[i].label for i in te}
    train_labels = {samples[i].label for i in tr}
    if test_labels - train_labels:
        raise LeakageError(f"test classes never seen in training: {sorted(test_labels - train_labels)}")
