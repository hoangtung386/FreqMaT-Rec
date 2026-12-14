"""Per-epoch training log (``history.csv``) for plotting learning curves.

RecBole only prints the epoch lines to a text log and returns the best validation result. :class:`HistoryTrainer`
also appends one CSV row per epoch, flushed immediately, so an interrupted run still leaves a usable curve. Only the
validation split is logged here; the test split is evaluated once, on the best checkpoint, after training.
"""

import csv
import math
import time
from pathlib import Path

import torch
from recbole.trainer import Trainer

LEARNED_SCALARS = ("extrap_dt", "pop_lambda")
LR_SCHEDULERS = ("none", "cosine", "linear")


def lr_factor(step: int, total: int, warmup: int, kind: str, min_ratio: float = 0.0) -> float:
    """Multiplier of the base learning rate at ``step``: linear warmup, then ``kind`` decay down to ``min_ratio``."""
    if kind not in LR_SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {LR_SCHEDULERS}, got {kind!r}")
    if warmup and step < warmup:
        return (step + 1) / warmup
    if kind == "none":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    shape = 0.5 * (1 + math.cos(math.pi * progress)) if kind == "cosine" else 1 - progress
    return min_ratio + (1 - min_ratio) * shape


class HistoryTrainer(Trainer):
    """RecBole ``Trainer`` that records epoch, loss, validation metrics, timings, memory and learned scalars."""

    def __init__(self, config, model, history_path: Path):
        super().__init__(config, model)
        self.history_path = Path(history_path)
        self.history: list[dict] = []
        self._row: dict = {}
        self._fieldnames: list[str] | None = None

    def fit(self, train_data, *args, **kwargs):
        """Install the per-step learning-rate schedule (if configured), then train as RecBole does."""
        kind = self.config["lr_scheduler"] or "none"
        warmup = int(self.config["warmup_steps"] or 0)
        if kind != "none" or warmup:
            total = int(self.config["epochs"]) * max(len(train_data), 1)
            ratio = float(self.config["min_lr_ratio"] or 0.0)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lambda step: lr_factor(step, total, warmup, kind, ratio)
            )
            step_optimizer = self.optimizer.step

            def step_and_schedule(*a, **k):
                out = step_optimizer(*a, **k)
                scheduler.step()
                return out

            self.optimizer.step = step_and_schedule
        return super().fit(train_data, *args, **kwargs)

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        start = time.time()
        total = super()._train_epoch(train_data, epoch_idx, loss_func, show_progress)
        batches = max(len(train_data), 1)
        mean = (sum(total) if isinstance(total, tuple) else total) / batches
        self._row = {
            "epoch": epoch_idx,
            "train_loss": round(mean, 6),
            "train_time_s": round(time.time() - start, 2),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
        return total

    def _valid_epoch(self, valid_data, show_progress=False):
        start = time.time()
        score, result = super()._valid_epoch(valid_data, show_progress)
        row = {
            **self._row,
            "valid_time_s": round(time.time() - start, 2),
            "valid_score": float(score),
            **{f"valid_{k}": float(v) for k, v in result.items()},
            "best_valid_score": max([float(score)] + [h["valid_score"] for h in self.history]),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else 0.0,
        }
        for name in LEARNED_SCALARS:
            param = getattr(self.model, name, None)
            if param is not None:
                row[name] = float(param)
        self.history.append(row)
        self._append(row)
        return score, result

    def _append(self, row: dict) -> None:
        new_file = self._fieldnames is None
        if new_file:
            self._fieldnames = list(row)
        with self.history_path.open("w" if new_file else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
