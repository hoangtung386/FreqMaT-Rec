"""Per-user test ranks from a trained checkpoint, for length-bucket analysis and paired significance tests."""

import json
from pathlib import Path

import numpy as np
import torch

from freqmat import paths
from freqmat.compat import allow_unsafe_torch_load


def _load(path: Path, device: str):
    allow_unsafe_torch_load()
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed

    from freqmat.models import resolve_model

    ckpt = torch.load(path, map_location="cpu")
    config = ckpt["config"]
    config["device"] = device
    config["data_path"] = str(paths.DATA_PROCESSED / config["dataset"])
    init_seed(config["seed"], config["reproducibility"])
    train, _, test = data_preparation(config, create_dataset(config))
    model = resolve_model(config["model"])(config, train.dataset).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), test


@torch.no_grad()
def user_ranks(run_dir: str | Path, device: str = "cuda") -> dict[str, np.ndarray]:
    """``{"user", "length", "rank"}`` for every test user (rank 1 = best; history items are excluded as in RecBole)."""
    run_dir = Path(run_dir)
    cache = run_dir / "per_user.npz"
    if cache.exists():
        return dict(np.load(cache))
    ckpt = next(run_dir.glob("*.pth"))
    model, test = _load(ckpt, device)
    users, lengths, ranks = [], [], []
    for interaction, history_index, positive_u, positive_i in test:
        scores = model.full_sort_predict(interaction.to(device)).float()
        scores[:, 0] = -float("inf")
        if history_index is not None:
            scores[history_index] = -float("inf")
        target = scores[positive_u.to(device), positive_i.to(device)]
        ranks.append((scores > target.unsqueeze(1)).sum(1).cpu().numpy() + 1)
        users.append(interaction["user_id"].cpu().numpy())
        lengths.append(interaction[model.ITEM_SEQ_LEN].cpu().numpy())
    out = {"user": np.concatenate(users), "length": np.concatenate(lengths), "rank": np.concatenate(ranks)}
    np.savez(cache, **out)
    return out


def ndcg_at(rank: np.ndarray, k: int = 10) -> np.ndarray:
    return np.where(rank <= k, 1.0 / np.log2(rank + 1.0), 0.0)


def check_against_metrics(run_dir: str | Path, ranks: dict[str, np.ndarray]) -> tuple[float, float]:
    """(recomputed, reported) test NDCG@10: they must agree to ~1e-4 or the replay is wrong."""
    reported = json.loads((Path(run_dir) / "metrics.json").read_text())["test"]["ndcg@10"]
    return float(ndcg_at(ranks["rank"]).mean()), float(reported)
