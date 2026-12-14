"""Check that a dataset can be trained: load it through RecBole, run a few real training steps, extrapolate the epoch.

e.g.  python scripts/check_data.py -d Amazon_Beauty --steps 30
"""

import argparse
import json

from freqmat.config import parse_overrides
from freqmat.training.check import check_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("-m", "--model", default="FreqMaT")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("-s", "--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    report = check_dataset(args.dataset, args.model, args.steps, parse_overrides(args.set))
    print("CHECK " + json.dumps(report))


if __name__ == "__main__":
    main()
