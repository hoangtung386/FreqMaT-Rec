"""Compute cost of every model: parameters, training time per epoch, inference time and peak GPU memory.

Run it ALONE on the GPU (other jobs distort the timings):  python scripts/cost_table.py -d Amazon_Beauty LastFM_sub
All models use hidden 64 / inner 256 (FreqMaT's own default config), the dataset's batch size and sequence length.
Time per epoch = measured seconds per training step (after warm-up, CUDA-synchronised) x steps per epoch.
Writes results/cost.tsv.
"""

import argparse
import time
from pathlib import Path

import torch

import run_baselines as rb
from freqmat.compat import allow_unsafe_torch_load
from freqmat.config import build_config

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["FreqMaT", *rb.MODELS]


def measure(model_name: str, dataset: str, steps: int, warmup: int) -> dict:
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed

    from freqmat.models import resolve_model

    extra = {"hidden_size": 64, "inner_size": 256, "stopping_step": 10}
    if model_name == "GRU4Rec":
        extra["embedding_size"] = 64
    config = build_config(model_name, dataset, extra)
    init_seed(config["seed"], config["reproducibility"])
    train, _, test = data_preparation(config, create_dataset(config))
    device = config["device"]
    net = resolve_model(model_name)(config, train.dataset).to(device)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net.train()
    t0 = None
    for n, batch in enumerate(train):
        if n == warmup:
            torch.cuda.synchronize()
            t0 = time.time()
        loss = net.calculate_loss(batch.to(device))
        loss = loss[0] if isinstance(loss, tuple) else loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if n + 1 == warmup + steps:
            break
    torch.cuda.synchronize()
    step_s = (time.time() - t0) / steps
    train_peak = torch.cuda.max_memory_allocated() / 2**30
    net.eval()
    with torch.no_grad():
        inter = next(iter(test))[0].to(device)
        net.full_sort_predict(inter)
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(10):
            net.full_sort_predict(inter)
        torch.cuda.synchronize()
        infer_ms = (time.time() - t1) / 10 * 1000
    return {
        "params": params,
        "epoch_s": step_s * len(train),
        "infer_ms_per_batch": infer_ms,
        "eval_batch": len(inter),
        "peak_gb": train_peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--datasets", nargs="+", default=["Amazon_Beauty", "LastFM_sub"])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    allow_unsafe_torch_load()
    rows = ["dataset\tmodel\tparams\ttrain_epoch_s\tinfer_ms_per_batch\teval_batch\tpeak_train_gb"]
    for d in args.datasets:
        for m in MODELS:
            try:
                r = measure(m, d, args.steps, args.warmup)
                rows.append(
                    f"{d}\t{m}\t{r['params']}\t{r['epoch_s']:.1f}\t{r['infer_ms_per_batch']:.1f}\t{r['eval_batch']}\t{r['peak_gb']:.2f}"
                )
            except Exception as err:  # keep going: one broken model must not stop the table
                rows.append(f"{d}\t{m}\tFAILED {type(err).__name__}: {err}\t\t\t\t")
            print(rows[-1], flush=True)
            torch.cuda.empty_cache()
    (ROOT / "results" / "cost.tsv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
