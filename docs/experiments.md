# Experiments

## Protocol
**Leave-one-out** split (per user, interactions sorted by time: the last one is the test target, the second-to-last the
validation target, the rest train), **full ranking** (no sampled metrics), 5-core filtering, metrics HR / NDCG / Recall @ {5, 10},
model selection on validation NDCG@10, cross-entropy loss, default seed 2024
(`configs/protocol.yaml`). Config layers, lowest to highest priority: `protocol.yaml` -> `model/<model>.yaml` ->
`dataset/<dataset>.yaml` -> command-line `-s key=value`.

## Single run
```bash
.venv/bin/python scripts/train.py -m FreqMaT -d Amazon_Beauty -e my_experiment -s freq_type=bsa
```
Artefacts go to `outputs/my_experiment/<timestamp>_FreqMaT_Amazon_Beauty_<hash>/`.

## Data split and leakage
- Per user, the interactions are sorted by time. The last interaction is the test target, the second-to-last is the
  validation target and everything before is training data. A validation sample's history is the training sequence; a
  test sample's history is the training sequence plus the validation item. This is the protocol of the compared papers.
- Leave-one-out is not a global temporal split: the validation/test target of one user can be older than a training
  target of another user. State this in the paper when comparing.
- The test split is evaluated once, on the checkpoint with the best **validation** NDCG@10. It is never used to pick
  the epoch, the checkpoint or any hyper-parameter, and `history.csv` logs validation only.
- Popularity statistics (`pop_debias`, `pop_align_weight`) are counted from training targets only.
- 5-core filtering is applied to the whole table before splitting (standard practice); it keeps only items and users
  with at least 5 interactions overall.
- Earlier results under the global temporal 80:10:10 split are kept in `outputs_temporal_80_10_10/` (git-ignored) and
  are not comparable with leave-one-out numbers.

## Full training on every dataset
```bash
.venv/bin/python scripts/run_all.py                          # all 13 datasets: at most 30 epochs, early stopping 10
.venv/bin/python scripts/run_all.py -d Amazon_Beauty --epochs 30 --patience 10
```
GPU: physical GPU 1 if the machine has one, otherwise GPU 0 (`FREQMAT_GPU=<id>` or `-s gpu_id=<id>` to force one).
Each dataset runs in a fresh process, so the GPU is empty and the model is re-initialised before the next one. The best
checkpoint (validation NDCG@10) is saved at every improvement and evaluated on test at the end. A CUDA out-of-memory
failure is retried once with half the batch size. Summary: `results/full.tsv`.

Per run, under `outputs/<experiment>/<timestamp>_<model>_<dataset>_<hash>/`:

| File | Content |
|---|---|
| `history.csv` | one row per epoch: train loss, epoch time, every validation metric, best score so far, peak GPU memory, learned `extrap_dt` and `pop_lambda` |
| `metrics.json` | final validation / test metrics of the best checkpoint, parameter count, peak GPU memory |
| `config.json` | the full resolved configuration |
| `*.pth` | best checkpoint |
| `log/` | RecBole text log (every epoch line, parameter summary) |
| `log_tensorboard/` | TensorBoard scalars (`Loss/Train`, validation score) |

Learning curves for the paper: `python scripts/plot_history.py outputs/full/* --out figures` (PDF and PNG per run).

Check memory and speed of a dataset before a long run: `python scripts/check_data.py -d <dataset>`.

## Ablation grid
`configs/ablation/freqmat_grid.yaml` defines variants (config overrides) and seeds.
```bash
.venv/bin/python scripts/run_ablation.py -d Amazon_Beauty                      # variants x seeds
```
Outputs: `results/ablation_<dataset>.tsv` (mean/std per variant) and `results/ablation_<dataset>_runs.tsv` (per run,
with status and relative `run_dir`). A failing run is recorded and the grid continues.

Differences between variants are typically ~0.001 NDCG, i.e. within seed noise: use several seeds before drawing conclusions.

## Oversmoothing
```bash
.venv/bin/python scripts/analyze_oversmoothing.py --ckpt attn_only=<ckpt> freqmat=<ckpt>
```
Writes `results/oversmoothing.{json,png}`.

## Baselines (TODO)
GRU4Rec, BERT4Rec, FMLP-Rec, BSARec, Mamba4Rec, LRURec: add as modules under `src/freqmat/models/` and register in
`CUSTOM_MODELS` (`src/freqmat/models/__init__.py`).

## Tuning (how the locked configuration was chosen)

Chosen on **validation** NDCG@10 only, on three development datasets (Amazon_Beauty, Amazon_Video_Games, LastFM_sub),
with early stopping 10. Test was not used. Baseline: the previous config (hidden 256, 2 layers, MoE, Adam, constant lr 1e-3).

| Config | Changes | Beauty | Video Games | LastFM_sub |
|---|---|---|---|---|
| previous | none | 0.0456 | 0.0626 | 0.1549 |
| A1 | AdamW, wd 0.05, clip 1.0, warmup + cosine, label smoothing 0.1 | 0.0486 | | |
| A2 | A1, hidden 128, inner 512, deep sup and pop align off | 0.0484 | | |
| A3 | A2, dropout 0.5, wd 0.1, 30 epochs | 0.0475 | | |
| A4 | A2, 1 layer, dense FFN, lr 5e-4 | 0.0515 | 0.0644 | 0.1680 |
| A5 | A4, dropout 0.2 | 0.0511 | 0.0646 | 0.1644 |
| **A6 (locked)** | A4, hidden 64, inner 256 | **0.0522** | **0.0672** | **0.1736** |

Smaller and simpler was better on every development dataset, and the validation curve no longer collapses after its
peak. Risk: the large datasets (ml-20m_sub, Gowalla) may want more capacity; check them per dataset.
