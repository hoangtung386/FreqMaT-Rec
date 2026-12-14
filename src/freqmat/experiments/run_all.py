"""Train one model on every dataset, one fresh process per dataset, and tabulate the results.

Each dataset runs in its own Python process (``scripts/train.py``). When the process exits the CUDA context is
destroyed, so the GPU is empty before the next dataset is loaded and the model is initialised again from scratch.
Checkpoints, ``history.csv``, ``metrics.json``, the RecBole log and TensorBoard files stay on disk under
``outputs/<experiment>/``. A run that ends with CUDA out-of-memory is retried once with half the batch size.
A dataset whose run directory already holds ``metrics.json`` is skipped, so the run can simply be started again
after an interruption, and it stops at once if the GPU itself fails (driver / hardware error) instead of failing
every remaining dataset.
"""

import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from freqmat import paths
from freqmat.config import build_config
from freqmat.gpu import choose_gpu

DATASETS = (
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
)
GPU_FAILURES = ("unspecified launch failure", "invalid argument to exchangeDevice", "CUDA error", "no CUDA GPUs")
SUMMARY_HEADER = "dataset\tstatus\tgpu_mb_before\tminutes\tbatch_size\tstdout"


@dataclass(frozen=True)
class RunSettings:
    """Everything that is the same for every dataset of one ``run_all`` invocation."""

    model: str = "FreqMaT"
    epochs: int | None = None  # None: whatever the config layers say (protocol.yaml, or configs/dataset/<name>.yaml)
    patience: int = 10
    seed: int = 2024
    experiment: str = "full"
    extra_overrides: tuple[str, ...] = field(default_factory=tuple)


def gpu_used_mb() -> int | None:
    """Memory in use on the GPU the runs will use, according to the driver (``None`` without ``nvidia-smi``)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", choose_gpu() or "0"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def finished_run(experiment: str, dataset: str) -> Path | None:
    """A completed run of ``dataset`` under ``outputs/<experiment>/`` (one that wrote ``metrics.json``)."""
    for run in sorted((paths.OUTPUTS / experiment).glob(f"*_{dataset}_*")):
        if (run / "metrics.json").exists():
            return run
    return None


def batch_size_for(dataset: str, model: str) -> int:
    """Training batch size the config layers give ``model`` on ``dataset``."""
    return int(build_config(model, dataset)["train_batch_size"])


def run_one(dataset: str, settings: RunSettings, log_dir: Path, batch_size: int | None = None) -> tuple[int, Path]:
    """Train ``dataset`` in a child process; returns its exit code and stdout log path."""
    overrides = [f"stopping_step={settings.patience}", f"seed={settings.seed}", *settings.extra_overrides]
    if settings.epochs is not None:
        overrides.insert(0, f"epochs={settings.epochs}")
    if batch_size:
        overrides.append(f"train_batch_size={batch_size}")
    log_file = log_dir / f"{dataset}{f'_bs{batch_size}' if batch_size else ''}.log"
    cmd = [sys.executable, str(paths.ROOT / "scripts" / "train.py"), "-m", settings.model, "-d", dataset]
    cmd += ["-e", settings.experiment, "-s", *overrides]
    with log_file.open("w") as stream:
        code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    return code, log_file


def run_all(datasets: tuple[str, ...] | list[str], settings: RunSettings) -> None:
    """Train ``settings.model`` on every dataset in turn, rewriting ``results/<experiment>.tsv`` after each one."""
    log_dir = paths.OUTPUTS / settings.experiment / "stdout"
    log_dir.mkdir(parents=True, exist_ok=True)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    summary = paths.RESULTS / f"{settings.experiment}.tsv"
    rows = [SUMMARY_HEADER]
    for dataset in datasets:
        done = finished_run(settings.experiment, dataset)
        if done is not None:
            print(f"== {dataset}  already finished ({done.name}), skipped", flush=True)
            rows.append(f"{dataset}\tdone\t\t\t\t{done}")
            continue
        before = gpu_used_mb()
        if before is None:
            raise SystemExit("nvidia-smi cannot reach the GPU: fix the driver / reboot, then start run_all.py again")
        print(f"== {dataset}  (GPU in use before: {before} MB)", flush=True)
        start = time.time()
        code, log_file = run_one(dataset, settings, log_dir)
        batch = batch_size_for(dataset, settings.model)
        if code != 0 and "out of memory" in log_file.read_text():
            batch //= 2
            print(f"   out of memory, retrying with train_batch_size={batch}", flush=True)
            code, log_file = run_one(dataset, settings, log_dir, batch)
        status = "ok" if code == 0 else f"failed (exit {code})"
        gpu_broken = code != 0 and any(msg in log_file.read_text() for msg in GPU_FAILURES)
        minutes = (time.time() - start) / 60
        print(f"   {status} in {minutes:.1f} min", flush=True)
        rows.append(f"{dataset}\t{status}\t{before}\t{minutes:.1f}\t{batch}\t{log_file}")
        summary.write_text("\n".join(rows) + "\n")
        if gpu_broken:
            raise SystemExit(
                f"GPU failure while training {dataset}; stopping. Start run_all.py again once the GPU is healthy."
            )
