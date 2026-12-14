"""Learning-curve figures from the ``history.csv`` files written during training (needs the ``analysis`` extra)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LEARNED_SCALARS = ("extrap_dt", "pop_lambda")
VALID_METRICS = (("valid_ndcg@10", "NDCG@10"), ("valid_recall@10", "Recall@10"))


def plot_run(run_dir: Path, out_dir: Path) -> Path | None:
    """Write ``<out_dir>/<run name>.pdf`` and ``.png``; ``None`` when the run has no ``history.csv``.

    Panels: training loss, validation NDCG@10 / Recall@10 with the best epoch marked, and the learned scalars when
    the run recorded any.
    """
    history = run_dir / "history.csv"
    if not history.exists():
        return None
    df = pd.read_csv(history)
    scalars = [c for c in LEARNED_SCALARS if c in df]
    n_panels = 3 if scalars else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 3.2), constrained_layout=True)
    axes[0].plot(df.epoch, df.train_loss)
    axes[0].set(xlabel="epoch", ylabel="training loss (mean per batch)", title="Training loss")
    best = df.loc[df.valid_score.idxmax()]
    for col, label in VALID_METRICS:
        if col in df:
            axes[1].plot(df.epoch, df[col], label=label)
    axes[1].axvline(best.epoch, color="grey", linestyle="--", linewidth=0.8, label=f"best epoch {int(best.epoch)}")
    axes[1].set(xlabel="epoch", ylabel="validation metric", title="Validation")
    axes[1].legend(frameon=False)
    if scalars:
        for col in scalars:
            axes[2].plot(df.epoch, df[col], label=col)
        axes[2].set(xlabel="epoch", title="Learned scalars")
        axes[2].legend(frameon=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{run_dir.name}.{ext}", dpi=200)
    plt.close(fig)
    return out_dir / f"{run_dir.name}.pdf"
