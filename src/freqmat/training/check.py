"""Check that a dataset can be trained: load it through RecBole, run a few real steps, extrapolate the epoch time."""

import resource
import time
from typing import Any

import torch

from freqmat.compat import allow_unsafe_torch_load
from freqmat.config import build_config

GIB = 2**30
WARMUP_STEPS = 5  # first steps include kernel compilation / autotuning, so the median skips them


def _train_steps(net, optimizer, loader, device, steps: int) -> tuple[list[float], torch.Tensor]:
    """Run up to ``steps`` real optimisation steps; returns the per-step seconds and the last loss."""
    net.train()
    times: list[float] = []
    loss = torch.zeros(())
    for i, batch in enumerate(loader):
        if i >= steps:
            break
        torch.cuda.synchronize()
        start = time.time()
        loss = net.calculate_loss(batch.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        times.append(time.time() - start)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {i}")
    return times, loss


@torch.no_grad()
def _eval_steps(net, loaders, device, n_items: int, steps: int) -> None:
    """Full-ranking scoring on the validation / test loaders (the code path evaluation uses)."""
    net.eval()
    for loader in loaders:
        for i, batch in enumerate(loader):
            if i >= steps:
                break
            scores = net.full_sort_predict(batch[0].to(device))
            if scores.shape[-1] != n_items:
                raise RuntimeError("full-sort scores must cover every item")


def _median(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def check_dataset(
    dataset: str, model: str = "FreqMaT", steps: int = 30, overrides: dict[str, Any] | None = None
) -> dict:
    """Load ``dataset`` and run ``steps`` train / eval batches; returns a report of sizes, speed and memory."""
    allow_unsafe_torch_load()
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed

    from freqmat.models import resolve_model

    config = build_config(model, dataset, overrides)
    init_seed(config["seed"], config["reproducibility"])
    start = time.time()
    data = create_dataset(config)
    train, valid, test = data_preparation(config, data)
    load_s = time.time() - start
    device = config["device"]
    net = resolve_model(model)(config, train.dataset).to(device)
    params = sum(p.numel() for p in net.parameters())
    optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"])
    times, loss = _train_steps(net, optimizer, train, device, steps)
    train_peak = torch.cuda.max_memory_allocated() / GIB
    train_reserved = torch.cuda.max_memory_reserved() / GIB
    _eval_steps(net, (valid, test), device, data.item_num, steps)
    step_s = _median(times[WARMUP_STEPS:] or times)
    return {
        "dataset": dataset,
        "users": data.user_num - 1,
        "items": data.item_num - 1,
        "interactions": int(data.inter_num),
        "train_batches": len(train),
        "batch_size": config["train_batch_size"],
        "max_len": config["MAX_ITEM_LIST_LENGTH"],
        "params_M": round(params / 1e6, 2),
        "load_s": round(load_s, 1),
        "step_s": round(step_s, 3),
        "epoch_min": round(step_s * len(train) / 60, 1),
        "train_peak_gpu_gb": round(train_peak, 2),
        "eval_peak_gpu_gb": round(torch.cuda.max_memory_allocated() / GIB, 2),
        "reserved_gpu_gb": round(max(train_reserved, torch.cuda.max_memory_reserved() / GIB), 2),
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / GIB, 2),
        "peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        "train_samples": len(train.dataset),
        "valid_samples": len(valid.dataset),
        "test_samples": len(test.dataset),
        "final_loss": round(float(loss), 3),
    }
