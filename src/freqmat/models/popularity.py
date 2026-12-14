"""Item popularity statistics for the debiasing terms of the training objective."""

import torch


def popularity_counts(dataset, n_items: int) -> torch.Tensor | None:
    """Per-item counts of the training targets in ``dataset`` ``(n_items,)``.

    ``dataset`` is RecBole's training split (``train_data.dataset``): one row per training sample, whose ``item_id`` is
    that sample's target. Validation and test targets are not in it, so the counts cannot leak them. Returns ``None``
    when the dataset exposes no interaction table.
    """
    inter = getattr(dataset, "inter_feat", None)
    if inter is None:
        return None
    iid = torch.as_tensor(inter[dataset.iid_field]).long()
    return torch.bincount(iid, minlength=n_items).float()


def head_mask(counts: torch.Tensor, head_frac: float) -> torch.Tensor:
    """Boolean ``(n_items,)`` mask of the most popular ``head_frac`` of the items that were seen in training."""
    seen = int((counts > 0).sum())
    k = max(1, round(head_frac * seen))
    mask = torch.zeros_like(counts, dtype=torch.bool)
    mask[counts.topk(k).indices] = True
    return mask & (counts > 0)


def head_tail_alignment(emb: torch.Tensor, valid: torch.Tensor, is_head: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between head and tail item embeddings inside each sequence (users with both kinds).

    ``emb`` is ``(B, N, D)``; ``valid`` and ``is_head`` are ``(B, N)`` masks (real items / popular items). The mean over
    all head-tail pairs of ``||e_i - e_j||^2`` equals ``E||e_i||^2 + E||e_j||^2 - 2 <E e_i, E e_j>``, so no pairwise
    matrix is built. Returns zero (still connected to the graph) when no sequence holds both kinds.
    """
    head = (is_head & valid).to(emb.dtype)
    tail = (~is_head & valid).to(emb.dtype)
    n_head, n_tail = head.sum(1), tail.sum(1)
    ok = (n_head > 0) & (n_tail > 0)
    if not ok.any():
        return emb.sum() * 0.0
    sq = emb.pow(2).sum(-1)
    h_mean = (head.unsqueeze(-1) * emb).sum(1) / n_head.clamp_min(1).unsqueeze(-1)
    t_mean = (tail.unsqueeze(-1) * emb).sum(1) / n_tail.clamp_min(1).unsqueeze(-1)
    pair = (head * sq).sum(1) / n_head.clamp_min(1) + (tail * sq).sum(1) / n_tail.clamp_min(1)
    pair = pair - 2 * (h_mean * t_mean).sum(-1)
    return pair[ok].mean()
