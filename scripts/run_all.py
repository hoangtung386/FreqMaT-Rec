"""Train one model on every dataset, one fresh process per dataset, and tabulate the results.

e.g.  python scripts/run_all.py                       # all 13 datasets with the locked config in configs/
      python scripts/run_all.py -d Amazon_Beauty ml-1m --epochs 30 --patience 10

See ``freqmat.experiments.run_all`` for what a run does (GPU release between datasets, OOM retry, resume).
"""

import argparse

from freqmat.experiments.run_all import DATASETS, RunSettings, run_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("-m", "--model", default="FreqMaT")
    parser.add_argument(
        "--epochs", type=int, default=None, help="default: the config layers (30 in protocol.yaml, or the dataset file)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="early-stopping patience in epochs (the project protocol uses 10)",
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("-e", "--experiment", default="full")
    parser.add_argument("-s", "--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    settings = RunSettings(
        model=args.model,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        experiment=args.experiment,
        extra_overrides=tuple(args.set),
    )
    run_all(args.datasets, settings)


if __name__ == "__main__":
    main()
