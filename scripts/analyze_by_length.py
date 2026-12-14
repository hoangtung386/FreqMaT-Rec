"""NDCG@10 by history length, and paired significance of FreqMaT against every baseline.

e.g.  python scripts/analyze_by_length.py -d LastFM_sub ml-1m
Per dataset it replays FreqMaT's seed-2024 checkpoint (``outputs/full``) and, for each baseline, the checkpoint of the
config with the best VALIDATION NDCG@10, to get one rank per test user.  Writes ``results/length_<dataset>.tsv``
(per-bucket NDCG@10) and appends ``results/significance.tsv`` (mean difference, 95% bootstrap CI, Wilcoxon p-value).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import run_baselines as rb
from freqmat.analysis.per_user import check_against_metrics, ndcg_at, user_ranks

ROOT = Path(__file__).resolve().parents[1]
EDGES = [(0, 5), (6, 10), (11, 20), (21, 50), (51, 10**9)]
LABELS = ["<=5", "6-10", "11-20", "21-50", ">50"]


def best_run(model: str, dataset: str) -> Path | None:
    found = []
    for tag in rb.configs(model):
        found += rb.runs(f"base_{model.lower()}_{tag}", model, dataset)[-1:]
    if not found:
        return None
    return max(found, key=lambda r: json.loads((r / "metrics.json").read_text())["valid"]["ndcg@10"])


def freqmat_run(dataset: str) -> Path:
    return rb.runs("full", "FreqMaT", dataset)[-1]


def bootstrap_ci(diff: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--datasets", nargs="+", default=list(rb.DATASETS))
    parser.add_argument("--models", nargs="+", default=list(rb.MODELS))
    args = parser.parse_args()
    sig = ["dataset\tbaseline\tfreqmat\tbaseline_ndcg\tdiff\tci_low\tci_high\twilcoxon_p"]
    for d in args.datasets:
        runs = {"FreqMaT": freqmat_run(d)}
        for m in args.models:
            r = best_run(m, d)
            if r is not None:
                runs[m] = r
        ranks = {m: user_ranks(r) for m, r in runs.items()}
        for m, r in runs.items():
            got, want = check_against_metrics(r, ranks[m])
            assert abs(got - want) < 2e-4, f"{m} {d}: replay {got:.4f} != reported {want:.4f}"
        order = ranks["FreqMaT"]["user"]
        nd = {}
        for m, x in ranks.items():
            idx = np.argsort(x["user"])
            assert np.array_equal(x["user"][idx], np.sort(order))
            nd[m] = ndcg_at(x["rank"])[idx]
        length = ranks["FreqMaT"]["length"][np.argsort(order)]
        rows = ["bucket\tusers\t" + "\t".join(nd)]
        for (lo, hi), label in zip(EDGES, LABELS, strict=True):
            sel = (length >= lo) & (length <= hi)
            if sel.sum() >= 30:
                rows.append(f"{label}\t{int(sel.sum())}\t" + "\t".join(f"{v[sel].mean():.4f}" for v in nd.values()))
        rows.append(f"all\t{len(length)}\t" + "\t".join(f"{v.mean():.4f}" for v in nd.values()))
        (ROOT / "results" / f"length_{d}.tsv").write_text("\n".join(rows) + "\n")
        print(f"== {d}\n" + "\n".join(rows))
        for m, v in nd.items():
            if m == "FreqMaT":
                continue
            diff = nd["FreqMaT"] - v
            lo, hi = bootstrap_ci(diff)
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            sig.append(
                f"{d}\t{m}\t{nd['FreqMaT'].mean():.4f}\t{v.mean():.4f}\t{diff.mean():+.4f}\t{lo:+.4f}\t{hi:+.4f}\t{p:.2e}"
            )
    out = ROOT / "results" / "significance.tsv"
    out.write_text("\n".join(sig) + "\n")
    print("\n".join(sig))


if __name__ == "__main__":
    main()
