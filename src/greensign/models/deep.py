"""Deep sequence baselines: Bi-LSTM with attention pooling, and a small transformer.

Both share one training recipe, so differences come from the architecture:
  * inputs standardised with statistics from the training set only;
  * AdamW, label smoothing, gradient clipping, and a cosine learning-rate decay
    over a fixed number of epochs (default). The number of epochs is a
    hyperparameter chosen once on validation signers (scripts/tune.py), never on
    test signers, and then fixed for every run;
  * seeded and deterministic on CPU, so the same config gives the same result.

An early-stopping mode (`early_stopping=True`) is kept for comparison: it holds
out training signers, stops on validation loss, then refits on all training data.
It proved unstable on BdSLW60 when only one small signer was held out.

`train_log` records the recipe and per-epoch history, saved in the run record.
"""
from __future__ import annotations

import copy
import io
import time

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from .base import SignClassifier, register


def _torch():
    import torch
    return torch


class _TorchClassifier(SignClassifier):
    def __init__(self, seed: int = 0, max_epochs: int = 60, schedule: str = "cosine",
                 early_stopping: bool = False, patience: int = 20, batch_size: int = 64,
                 lr: float = 1e-3, weight_decay: float = 1e-4, label_smoothing: float = 0.1,
                 val_fraction: float = 0.1, refit: bool = True, threads: int | None = None,
                 verbose: bool = False, **arch):
        if schedule not in {"cosine", "constant"}:
            raise ValueError("schedule must be 'cosine' or 'constant'")
        self.schedule, self.early_stopping = schedule, early_stopping
        self.seed, self.max_epochs, self.patience, self.batch_size = seed, max_epochs, patience, batch_size
        self.lr, self.weight_decay, self.label_smoothing = lr, weight_decay, label_smoothing
        self.val_fraction, self.refit, self.threads, self.verbose, self.arch = (
            val_fraction, refit, threads, verbose, arch)
        self.net = None
        self.train_log: dict = {}

    # -- subclasses build the network -------------------------------------------------
    def _build(self, n_frames: int, n_features: int, n_classes: int):
        raise NotImplementedError

    # -- training ------------------------------------------------------------------------
    def _split_val(self, y: np.ndarray, groups: np.ndarray | None = None):
        if groups is not None and self.val_fraction > 0:
            names = np.unique(groups)
            k = max(1, int(round(self.val_fraction * len(names))))
            if len(names) > k:
                held = np.random.default_rng(self.seed).choice(names, size=k, replace=False)
                is_val = np.isin(groups, held)
                if set(np.unique(y[~is_val])) == set(np.unique(y)):   # every class still trained on
                    return np.flatnonzero(~is_val), np.flatnonzero(is_val)
        _, counts = np.unique(y, return_counts=True)
        n_val = int(round(self.val_fraction * len(y)))
        if self.val_fraction <= 0 or counts.min() < 2 or n_val < len(counts):
            return np.arange(len(y)), None          # too little data: fixed-length training
        sss = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=self.seed)
        return next(sss.split(np.zeros(len(y)), y))

    def fit(self, x, y, groups=None):
        torch = _torch()
        if self.threads:
            torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.classes_ = np.unique(y)
        index = {c: i for i, c in enumerate(self.classes_)}
        yi = np.array([index[c] for c in y])
        t0 = time.time()
        if not self.early_stopping:                 # fixed recipe: all training data, fixed epochs
            history, _ = self._train(x, yi, np.arange(len(yi)), None, self.max_epochs)
            self.train_log = {"recipe": f"{self.schedule}, {self.max_epochs} epochs", "epochs_run": len(history),
                              "best_epoch": len(history), "best_val_loss": None, "best_val_acc": None,
                              "val_by": "none", "n_val": 0, "refit": False,
                              "seconds": round(time.time() - t0, 2), "history": history}
            return self
        tr, va = self._split_val(yi, None if groups is None else np.asarray(groups))
        history, best_epoch = self._train(x, yi, tr, va, self.max_epochs)
        refit = self.refit and va is not None and best_epoch > 0
        if refit:                                   # same seed, all training data, chosen length
            self._train(x, yi, np.arange(len(yi)), None, best_epoch)
        best_row = history[best_epoch - 1] if best_epoch else history[-1]
        self.train_log = {"epochs_run": len(history), "best_epoch": best_epoch or len(history),
                          "best_val_loss": best_row.get("val_loss"), "best_val_acc": best_row.get("val_acc"),
                          "val_by": "none" if va is None else ("signers" if groups is not None else "random"),
                          "n_val": 0 if va is None else int(len(va)), "refit": refit,
                          "recipe": f"early stopping (patience {self.patience}), {self.schedule}",
                          "seconds": round(time.time() - t0, 2), "history": history}
        return self

    def _train(self, x, yi, tr, va, epochs):
        torch = _torch()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mean_ = x[tr].mean(axis=(0, 1), keepdims=True).astype(np.float32)
        self.std_ = (x[tr].std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
        xs = torch.from_numpy(((x - self.mean_) / self.std_).astype(np.float32))
        ys = torch.from_numpy(yi).long()
        self.net = self._build(x.shape[1], x.shape[2], len(self.classes_))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
        steps = epochs * int(np.ceil(len(tr) / self.batch_size))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if self.schedule == "cosine" else None
        best, best_state, best_epoch, bad, history = float("inf"), None, 0, 0, []
        for epoch in range(1, epochs + 1):
            self.net.train()
            order = rng.permutation(tr)
            total = 0.0
            for i in range(0, len(order), self.batch_size):
                b = torch.from_numpy(order[i:i + self.batch_size])
                opt.zero_grad()
                loss = loss_fn(self.net(xs[b]), ys[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
                total += loss.item() * len(b)
            row = {"epoch": epoch, "loss": total / len(tr), "lr": opt.param_groups[0]["lr"]}
            history.append(row)
            if va is None:
                continue
            logits = self._logits(xs[va])
            row["val_loss"] = float(torch.nn.functional.cross_entropy(logits, ys[va]))
            row["val_acc"] = float((logits.argmax(1) == ys[va]).float().mean())
            if self.verbose:
                print(f"epoch {epoch}: loss {row['loss']:.3f} val loss {row['val_loss']:.3f} acc {row['val_acc']:.3f}")
            if row["val_loss"] < best:
                best, best_epoch, bad = row["val_loss"], epoch, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return history, best_epoch

    def _logits(self, xs):
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(xs[i:i + 512]) for i in range(0, len(xs), 512)])

    def predict(self, x):
        torch = _torch()
        xs = torch.from_numpy(((x - self.mean_) / self.std_).astype(np.float32))
        return self.classes_[self._logits(xs).argmax(1).numpy()]

    def n_parameters(self):
        return int(sum(p.numel() for p in self.net.parameters()))

    def size_bytes(self):
        buf = io.BytesIO()
        _torch().save(self.net.state_dict(), buf)
        return buf.getbuffer().nbytes

    def __getstate__(self):           # keep pickling (used elsewhere) cheap and torch-free
        d = self.__dict__.copy()
        d["net"] = None
        return d


def _bilstm(n_features, n_classes, hidden=64, layers=2, dropout=0.3):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                                bidirectional=True, dropout=dropout if layers > 1 else 0.0)
            self.att = nn.Linear(2 * hidden, 1)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(2 * hidden, n_classes)

        def forward(self, x):
            h, _ = self.lstm(x)                              # (B, T, 2H)
            w = torch.softmax(self.att(h).squeeze(-1), dim=1)  # attention over time
            return self.out(self.drop((h * w.unsqueeze(-1)).sum(1)))

    return Net()


def _transformer(n_frames, n_features, n_classes, d_model=64, heads=4, layers=2, ff=128, dropout=0.1):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_features, d_model)
            self.pos = nn.Parameter(torch.zeros(1, n_frames, d_model))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.out = nn.Linear(d_model, n_classes)

        def forward(self, x):
            h = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
            return self.out(self.norm(h.mean(1)))

    return Net()


@register
class BiLSTMClassifier(_TorchClassifier):
    name = "bilstm"

    def _build(self, n_frames, n_features, n_classes):
        return _bilstm(n_features, n_classes, **self.arch)


@register
class TransformerClassifier(_TorchClassifier):
    name = "transformer"

    def _build(self, n_frames, n_features, n_classes):
        return _transformer(n_frames, n_features, n_classes, **self.arch)
