"""Experiment configuration: YAML in, validated dataclasses out, with a stable hash."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    source: str = "synthetic"            # synthetic | extracted | npy_tree | packed
    path: str | None = None
    name_pattern: str | None = None       # default depends on source
    synthetic: dict = field(default_factory=lambda: {"n_classes": 8, "n_signers": 6, "reps": 5})


@dataclass
class SplitConfig:
    protocol: str = "random"             # random | recordings | signers
    test_size: float = 0.2
    test_signers: list[str] | None = None
    n_test_signers: int = 2
    train_fraction: float = 1.0


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    model: str = "svm"
    model_params: dict = field(default_factory=dict)
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    n_frames: int = 32
    mirror_left: bool = True
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    country_iso: str = "BGD"
    use_codecarbon: bool = True
    inference_min_seconds: float = 3.0
    threads: int | None = 2              # same compute on every machine; None = library defaults
    output_dir: str = "results"          # records go to <output_dir>/<machine label>/

    def validate(self) -> "ExperimentConfig":
        if self.data.source not in {"synthetic", "extracted", "npy_tree", "packed"}:
            raise ValueError(f"data.source must be synthetic, extracted, npy_tree or packed, not {self.data.source!r}")
        if self.data.source != "synthetic" and not self.data.path:
            raise ValueError("data.path is required for real data")
        if self.split.protocol not in {"random", "recordings", "signers"}:
            raise ValueError(f"split.protocol must be random, recordings or signers, not {self.split.protocol!r}")
        if not 0 < self.split.test_size < 1:
            raise ValueError("split.test_size must be between 0 and 1")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads must be >= 1 or null")
        if self.n_frames < 4:
            raise ValueError("n_frames must be >= 4")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def load_config(path: str | Path, overrides: dict | None = None) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key, value in (overrides or {}).items():   # dotted keys, e.g. "split.protocol"
        node = raw
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    known = set(ExperimentConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    data = DataConfig(**raw.pop("data", {}))
    split = SplitConfig(**raw.pop("split", {}))
    return ExperimentConfig(data=data, split=split, **raw).validate()
