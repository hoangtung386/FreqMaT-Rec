"""Train the RecBole baselines under the project protocol and pick each model's best config on VALIDATION.

e.g.  python scripts/run_baselines.py --models SASRec FEARec        # one worker
      python scripts/run_baselines.py --summary                      # (re)write results/baselines.tsv

Every model runs two sizes (hidden 64 / inner 256 and hidden 128 / inner 512) with RecBole's default dropout, the
same optimizer, schedule, batch size, seed, epochs (60) and early stopping (10) as FreqMaT. The size with the higher
validation NDCG@10 is the one reported; its test metrics go to ``results/baselines.tsv``.
Finished runs are skipped, so an interrupted worker can simply be started again.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, RES = ROOT / "outputs", ROOT / "results"
MODELS = ("SASRec", "GRU4Rec", "LightSANs", "BERT4Rec", "FEARec", "FMLPRec", "BSARec")
DATASETS = (  # cheap first
    "Amazon_Beauty",
    "Amazon_Toys_and_Games",
    "Amazon_Video_Games",
    "Amazon_Sports_and_Outdoors",
    "LastFM_sub",
    "ml-1m",
)
SIZES = {"h64": (64, 256), "h128": (128, 512)}
# Extra SASRec settings in the spirit of the original paper (Adam, lr 1e-3, no weight decay, no lr schedule), chosen
# among all SASRec runs on validation only.
SASREC_TUNED = {
    "t1": [64, 256, 0.2],
    "t2": [64, 256, 0.5],
    "t3": [128, 512, 0.2],
    "t4": [128, 512, 0.5],
}
TUNED_SETS = ["learning_rate=0.001", "weight_decay=0", "lr_scheduler=none", "warmup_steps=0"]


def configs(model: str) -> dict[str, list[str]]:
    """Tag -> config overrides of every run a model gets."""
    out = {tag: overrides(model, h, i) for tag, (h, i) in SIZES.items()}
    if model == "SASRec":
        for tag, (h, i, p) in SASREC_TUNED.items():
            out[tag] = [*overrides(model, h, i), f"hidden_dropout_prob={p}", f"attn_dropout_prob={p}", *TUNED_SETS]
    return out


def overrides(model: str, hidden: int, inner: int) -> list[str]:
    sets = [f"hidden_size={hidden}", f"inner_size={inner}"]
    if model == "GRU4Rec":
        sets.append(f"embedding_size={hidden}")
    return sets


def runs(experiment: str, model: str, dataset: str) -> list[Path]:
    return sorted(p for p in (OUT / experiment).glob(f"*_{model}_{dataset}_*") if (p / "metrics.json").exists())


def train(models, datasets, only_tags=()) -> None:
    for model in models:
        for tag, sets in configs(model).items():
            if only_tags and tag not in only_tags:
                continue
            cmd = [sys.executable, str(ROOT / "scripts" / "run_all.py"), "-d", *datasets, "-m", model]
            cmd += ["-e", f"base_{model.lower()}_{tag}", "--epochs", "60", "-s", *sets]
            print("RUN", " ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, check=False, cwd=ROOT)


def summary(models, datasets) -> None:
    lines = ["model\tdataset\tsize\tparams\tvalid_ndcg10\ttest_ndcg10\ttest_hit10\ttest_recall10"]
    for model in models:
        for dataset in datasets:
            found = []
            for tag in configs(model):
                runs_done = runs(f"base_{model.lower()}_{tag}", model, dataset)[-1:]
                found.extend((json.loads((run / "metrics.json").read_text()), tag) for run in runs_done)
            if found:
                m, tag = max(found, key=lambda x: x[0]["valid"]["ndcg@10"])
                t = m["test"]
                lines.append(
                    f"{model}\t{dataset}\t{tag}\t{m['params']}\t{m['valid']['ndcg@10']}\t{t['ndcg@10']}\t{t['hit@10']}\t{t['recall@10']}"
                )
    RES.mkdir(exist_ok=True)
    (RES / "baselines.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("-d", "--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--tags", nargs="*", default=[], help="only these config tags (h64 h128 t1..t4)")
    parser.add_argument("--summary", action="store_true", help="only (re)write results/baselines.tsv")
    args = parser.parse_args()
    if not args.summary:
        train(args.models, args.datasets, args.tags)
    summary(MODELS if args.summary else args.models, args.datasets)


if __name__ == "__main__":
    main()
