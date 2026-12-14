"""Consolidate the finished runs into the tables the paper uses (written to ``results/``).

* ``final_comparison.tsv``  - test NDCG@10 per dataset: every baseline (config chosen on
  validation) and FreqMaT (mean/std over seeds)
* ``ablation_3seeds_<dataset>.tsv`` - ablation variants, mean/std over seeds, parsed from the ablation stdout logs
  (the per-run tsv written by ``run_ablation.py`` is overwritten by each parallel seed process, the logs are not)
"""

import ast
import csv
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import run_baselines as rb

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "outputs"
SEED_EXPERIMENTS = ("full", "full_s2025", "full_s2026")
ABLATIONS = {  # dataset -> (stdout logs, tsv holding the seeds that predate the logs)
    "LastFM_sub": (["abl_lastfm_s2025.log", "abl_lastfm_s2026.log"], RES / "backup" / "ablation_LastFM_sub_runs.tsv"),
    "Amazon_Video_Games": (["abl_videogames.log"], None),
}


def freqmat_scores(dataset: str) -> list[float]:
    return [
        json.loads(f.read_text())["test"]["ndcg@10"]
        for exp in SEED_EXPERIMENTS
        for f in sorted((OUT / exp).glob(f"*_FreqMaT_{dataset}_*/metrics.json"))
    ]


def comparison() -> None:
    rows = list(csv.DictReader((RES / "baselines.tsv").open(), delimiter="\t"))
    best = {(r["model"], r["dataset"]): r for r in rows}
    head = ["dataset", *rb.MODELS, "FreqMaT_mean", "FreqMaT_std", "FreqMaT_n_seeds"]
    lines = ["\t".join(head)]
    for d in rb.DATASETS:
        cells = [best[(m, d)]["test_ndcg10"] if (m, d) in best else "NA" for m in rb.MODELS]
        xs = freqmat_scores(d)
        lines.append("\t".join([d, *cells, f"{st.mean(xs):.4f}", f"{st.pstdev(xs):.4f}", str(len(xs))]))
    (RES / "final_comparison.tsv").write_text("\n".join(lines) + "\n")


def ablation(dataset: str, logs: list[str], earlier: Path | None) -> None:
    scores: dict[str, dict[int, float]] = defaultdict(dict)
    for name in logs:
        cur = None
        for line in (OUT / name).read_text().splitlines():
            m = re.match(r"== (\w+) seed=(\d+)", line)
            if m:
                cur = (m.group(1), int(m.group(2)))
            elif line.startswith("   {") and cur:
                scores[cur[0]][cur[1]] = ast.literal_eval(line.strip())["ndcg@10"]
    if earlier is not None:
        for r in csv.DictReader(earlier.open(), delimiter="\t"):
            if r["status"] == "ok":
                scores[r["variant"]][int(r["seed"])] = float(r["test_ndcg@10"])
    full = st.mean(scores["full"].values())
    lines = ["variant\tmean\tstd\tn_seeds\tdelta_vs_full\tper_seed"]
    for variant, by_seed in scores.items():
        xs = list(by_seed.values())
        per_seed = " ".join(f"{s}:{v:.4f}" for s, v in sorted(by_seed.items()))
        lines.append(
            f"{variant}\t{st.mean(xs):.4f}\t{st.pstdev(xs):.4f}\t{len(xs)}\t{st.mean(xs) - full:+.4f}\t{per_seed}"
        )
    (RES / f"ablation_3seeds_{dataset}.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    comparison()
    for ds, (logs, earlier) in ABLATIONS.items():
        ablation(ds, logs, earlier)
