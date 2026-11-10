"""Common interface every classifier implements, so the runner treats them identically."""
from __future__ import annotations

import pickle
from abc import ABC, abstractmethod

import numpy as np


class SignClassifier(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "SignClassifier":
        """x: (N, T, 225) preprocessed landmarks; y: (N,) integer labels.

        groups: optional (N,) signer ids of the training clips, for models that
        hold out data for model selection. Never contains test signers.
        """

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return (N,) integer labels."""

    def n_parameters(self) -> int | None:
        return None

    def size_bytes(self) -> int:
        """Serialised model size; models with framework-specific formats override this."""
        return len(pickle.dumps(self))


REGISTRY: dict[str, type[SignClassifier]] = {}


def register(cls: type[SignClassifier]) -> type[SignClassifier]:
    REGISTRY[cls.name] = cls
    return cls


def build(name: str, **params) -> SignClassifier:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](**params)
