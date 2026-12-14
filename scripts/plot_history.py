"""Plot learning curves from the ``history.csv`` files written during training.

e.g.  python scripts/plot_history.py outputs/full/*Amazon_Beauty*          # one run directory
      python scripts/plot_history.py outputs/full/* --out figures/curves   # every run, one figure each

Writes ``<out>/<run name>.pdf`` and ``.png``: training loss, validation NDCG@10 / Recall@10 with the best epoch
marked, and the learned scalars (``extrap_dt``, ``pop_lambda``) when present.
"""

import argparse
from pathlib import Path

from freqmat.analysis.history_plot import plot_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories (each holds a history.csv)")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    for run in args.runs:
        written = plot_run(run, args.out)
        print(f"{run.name}: {written or 'no history.csv, skipped'}")


if __name__ == "__main__":
    main()
