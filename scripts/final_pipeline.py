"""Unattended end-to-end pipeline, meant to be started once with ``setsid nohup`` and left alone.

1. wait for the tuning runs (``scripts/``-driven ``grid_g1`` and ``small60`` experiments) to finish;
2. choose each dataset's size / epochs on VALIDATION NDCG@10 only and write them into ``configs/dataset/<name>.yaml``;
3. delete the old ``outputs/full`` and the tuning checkpoints, then train FreqMaT on all 13 datasets (``full``);
4. train RecBole SASRec on all 13 datasets with 3 configurations, keep the best per dataset on validation;
5. repeat FreqMaT and the best SASRec for two more seeds on the five cheapest standard datasets;
6. write ``results/final_summary.tsv`` (every run) and ``results/final_mean_std.tsv`` (per model and dataset).

Every step is resumable: finished runs are skipped, and ``outputs/.pipeline_selected`` stops step 2/3's deletions from
repeating.  Everything runs on the GPU that ``freqmat.gpu.choose_gpu`` picks (physical GPU 1).
Progress: ``outputs/pipeline.log``; state: ``results/pipeline_status.txt``.
"""

import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, RES, DS_CFG = ROOT / "outputs", ROOT / "results", ROOT / "configs" / "dataset"
PY = sys.executable
ALL = [
    "Amazon_Beauty",
    "Amazon_Toys_and_Games",
    "Amazon_Video_Games",
    "Amazon_Sports_and_Outdoors",
    "MassiveSTEPS_NewYork",
    "KuaiRand_1K_sub",
    "LastFM_sub",
    "ml-20m_sub",
    "Yelp_sub",
    "Gowalla_CA",
    "Gowalla_TX",
    "Amazon_Books_sub",
    "ml-1m",
]
LARGE = ["ml-1m", "ml-20m_sub", "Gowalla_CA", "Gowalla_TX", "Yelp_sub", "Amazon_Books_sub"]
SMALL = [d for d in ALL if d not in LARGE]
DEV_SMALL = ["Amazon_Beauty", "Amazon_Video_Games", "LastFM_sub"]
SEED_DATASETS = [
    "Amazon_Beauty",
    "Amazon_Toys_and_Games",
    "Amazon_Video_Games",
    "Amazon_Sports_and_Outdoors",
    "LastFM_sub",
]
EXTRA_SEEDS = [2025, 2026]
BIG = {"hidden_size": 128, "inner_size": 512}
SASREC = {  # equal-ish tuning budget: three configurations, best picked per dataset on validation
    "sasrec_s1": ["hidden_size=64", "inner_size=256", "n_layers=2", "hidden_dropout_prob=0.5", "attn_dropout_prob=0.5"],
    "sasrec_s2": ["hidden_size=64", "inner_size=256", "n_layers=2", "hidden_dropout_prob=0.2", "attn_dropout_prob=0.2"],
    "sasrec_s3": [
        "hidden_size=128",
        "inner_size=512",
        "n_layers=2",
        "hidden_dropout_prob=0.3",
        "attn_dropout_prob=0.3",
    ],
}
BLOCK = re.compile(r"\n?# --- tuned.*?# --- end tuned\n?", re.S)


def log(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with (RES / "pipeline_status.txt").open("a") as f:
        f.write(line + "\n")


def runs(experiment: str, model: str, dataset: str) -> list[Path]:
    return sorted(p for p in (OUT / experiment).glob(f"*_{model}_{dataset}_*") if (p / "metrics.json").exists())


def metrics(run: Path) -> dict:
    return json.loads((run / "metrics.json").read_text())


def valid_ndcg(experiment: str, model: str, dataset: str) -> float | None:
    found = runs(experiment, model, dataset)
    return metrics(found[-1])["valid"]["ndcg@10"] if found else None


def run_all(datasets, experiment, model="FreqMaT", seed=2024, epochs=None, sets=()) -> None:
    cmd = [
        PY,
        str(ROOT / "scripts" / "run_all.py"),
        "-d",
        *datasets,
        "-m",
        model,
        "-e",
        experiment,
        "--seed",
        str(seed),
    ]
    if epochs:
        cmd += ["--epochs", str(epochs)]
    if sets:
        cmd += ["-s", *sets]
    log("RUN " + " ".join(cmd[2:]))
    with (OUT / "pipeline.log").open("a") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False, cwd=ROOT)


def wait_for_tuning() -> None:
    while subprocess.run(["pgrep", "-f", "stage2[.]sh"], capture_output=True).returncode == 0:
        time.sleep(60)


def write_tuned(dataset: str, entries: dict) -> None:
    path = DS_CFG / f"{dataset}.yaml"
    text = BLOCK.sub("", path.read_text() if path.exists() else "").rstrip("\n")
    if entries:
        body = "\n".join(f"{k}: {v}" for k, v in entries.items())
        text += f"\n# --- tuned (scripts/final_pipeline.py, validation NDCG@10)\n{body}\n# --- end tuned\n"
    else:
        text += "\n"
    text = text.lstrip("\n")
    if text.strip():
        path.write_text(text)
    elif path.exists():
        path.unlink()  # an empty YAML file makes RecBole fail (it loads None)


def select_configs() -> None:
    marker = OUT / ".pipeline_selected"
    if marker.exists():
        log("selection already done, skipped")
        return
    chosen, report = {}, {}
    for d in LARGE:
        a6, g1 = valid_ndcg("full", "FreqMaT", d), valid_ndcg("grid_g1", "FreqMaT", d)
        use_g1 = g1 is not None and (a6 is None or g1 > a6)
        chosen[d] = {**BIG, "epochs": 60} if use_g1 else {}
        report[d] = {"A6_30ep_valid": a6, "G1_60ep_valid": g1, "choice": "G1" if use_g1 else "A6"}
    gains = []
    for d in DEV_SMALL:
        a6, s60 = valid_ndcg("full", "FreqMaT", d), valid_ndcg("small60", "FreqMaT", d)
        if a6 and s60:
            gains.append(s60 / a6 - 1)
    longer = bool(gains) and statistics.mean(gains) > 0.005
    for d in SMALL:
        chosen[d] = {"epochs": 60} if longer else {}
    report["small_group"] = {"mean_gain_of_60_epochs": statistics.mean(gains) if gains else None, "epochs60": longer}
    for d, entries in chosen.items():
        write_tuned(d, entries)
    RES.mkdir(exist_ok=True)
    (RES / "selection.json").write_text(json.dumps(report, indent=2))
    log(f"selection: {json.dumps(report)}")
    subprocess.run(["rm", "-rf", str(OUT / "full"), str(RES / "full.tsv")], check=False)
    for exp in ("grid_g1", "grid_g2", "grid_g3", "grid_g4", "small60"):  # keep history/metrics, drop checkpoints
        for ckpt in (OUT / exp).glob("*/*.pth"):
            ckpt.unlink()
    marker.write_text("done\n")


def best_sasrec(dataset: str) -> tuple[str, list[str]] | None:
    scored = [(valid_ndcg(e, "SASRec", dataset), e) for e in SASREC]
    scored = [(v, e) for v, e in scored if v is not None]
    if not scored:
        return None
    return (best := max(scored))[1], SASREC[best[1]]


def aggregate() -> None:
    rows = []
    sources = [("FreqMaT", "full", 2024)] + [("FreqMaT", f"full_s{s}", s) for s in EXTRA_SEEDS]
    sources += [("SASRec", f"sasrec_best_s{s}", s) for s in EXTRA_SEEDS]
    for d in ALL:
        for model, exp, seed in sources:
            rows.extend((model, d, seed, r) for r in runs(exp, model, d)[-1:])
        best = best_sasrec(d)
        if best:
            rows.append(("SASRec", d, 2024, runs(best[0], "SASRec", d)[-1]))
    head = "model\tdataset\tseed\tparams\tvalid_ndcg10\ttest_ndcg10\ttest_hit10\ttest_recall10\trun"
    lines, groups = [head], {}
    for model, d, seed, r in rows:
        m = metrics(r)
        t = m["test"]
        lines.append(
            f"{model}\t{d}\t{seed}\t{m['params']}\t{m['valid']['ndcg@10']}\t{t['ndcg@10']}\t{t['hit@10']}\t{t['recall@10']}\t{r.name}"
        )
        groups.setdefault((model, d), []).append((t["ndcg@10"], t["hit@10"]))
    (RES / "final_summary.tsv").write_text("\n".join(lines) + "\n")
    out = ["model\tdataset\tn_seeds\tndcg10_mean\tndcg10_std\thit10_mean\thit10_std"]
    for (model, d), vals in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n, h = [v[0] for v in vals], [v[1] for v in vals]
        sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
        out.append(
            f"{model}\t{d}\t{len(vals)}\t{statistics.mean(n):.4f}\t{sd(n):.4f}\t{statistics.mean(h):.4f}\t{sd(h):.4f}"
        )
    (RES / "final_mean_std.tsv").write_text("\n".join(out) + "\n")
    log("aggregated: results/final_summary.tsv, results/final_mean_std.tsv")


def main() -> None:
    RES.mkdir(exist_ok=True)
    log("pipeline start; waiting for tuning runs")
    wait_for_tuning()
    select_configs()
    run_all(ALL, "full")  # FreqMaT, per-dataset config from configs/dataset/<name>.yaml
    if not any(runs("full", "FreqMaT", d) for d in ALL):
        log("FAILED: no FreqMaT run finished, see outputs/pipeline.log; stopping instead of running the rest")
        sys.exit(1)
    for exp, sets in SASREC.items():
        run_all(ALL, exp, "SASRec", epochs=60, sets=sets)
    aggregate()
    for seed in EXTRA_SEEDS:
        run_all(SEED_DATASETS, f"full_s{seed}", seed=seed)
        for d in SEED_DATASETS:
            best = best_sasrec(d)
            if best:
                run_all([d], f"sasrec_best_s{seed}", "SASRec", seed=seed, epochs=60, sets=best[1])
        aggregate()
    log("pipeline finished")


if __name__ == "__main__":
    main()
