"""``freqmat.experiments.run_all``: resume, command line, OOM retry and GPU-failure stop (no real training)."""

import subprocess
import sys

import pytest

from freqmat import paths
from freqmat.experiments import run_all as ra


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(ra, "gpu_used_mb", lambda: 29)
    monkeypatch.setattr(ra, "batch_size_for", lambda *_: 256)
    return tmp_path


def fake_train(monkeypatch, outcomes):
    """Replace the child process: each call writes the next ``(exit code, log text)`` and records the command."""
    calls = []

    def run(cmd, stdout, **_):
        code, text = outcomes[len(calls)]
        stdout.write(text)
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(ra.subprocess, "run", run)
    return calls


def test_finished_run_needs_metrics_json(sandbox):
    run = paths.OUTPUTS / "exp" / "20240101-000000_FreqMaT_Beauty_abc123"
    run.mkdir(parents=True)
    assert ra.finished_run("exp", "Beauty") is None
    (run / "metrics.json").write_text("{}")
    assert ra.finished_run("exp", "Beauty") == run


def test_run_one_passes_settings_as_overrides(sandbox, monkeypatch):
    calls = fake_train(monkeypatch, [(0, "")])
    settings = ra.RunSettings(epochs=7, patience=3, seed=5, experiment="exp", extra_overrides=("use_freq=false",))
    log_dir = sandbox / "logs"
    log_dir.mkdir()
    code, log = ra.run_one("Beauty", settings, log_dir, batch_size=64)
    assert code == 0 and log.name == "Beauty_bs64.log"
    cmd = calls[0]
    assert cmd[0] == sys.executable and cmd[cmd.index("-d") + 1] == "Beauty"
    assert cmd[cmd.index("-s") + 1 :] == [
        "epochs=7",
        "stopping_step=3",
        "seed=5",
        "use_freq=false",
        "train_batch_size=64",
    ]


def test_out_of_memory_is_retried_with_half_the_batch(sandbox, monkeypatch):
    calls = fake_train(monkeypatch, [(1, "CUDA out of memory"), (0, "")])
    ra.run_all(["Beauty"], ra.RunSettings(experiment="exp"))
    assert len(calls) == 2 and "train_batch_size=128" in calls[1]
    rows = (paths.RESULTS / "exp.tsv").read_text().splitlines()
    assert rows[0] == ra.SUMMARY_HEADER
    assert rows[1].split("\t")[:3] == ["Beauty", "ok", "29"] and rows[1].split("\t")[4] == "128"


def test_gpu_failure_stops_the_remaining_datasets(sandbox, monkeypatch):
    calls = fake_train(monkeypatch, [(1, "unspecified launch failure")])
    with pytest.raises(SystemExit, match="GPU failure"):
        ra.run_all(["Beauty", "ml-1m"], ra.RunSettings(experiment="exp"))
    assert len(calls) == 1


def test_epochs_are_left_to_the_config_unless_given(sandbox, monkeypatch):
    calls = fake_train(monkeypatch, [(0, ""), (0, "")])
    log_dir = sandbox / "logs"
    log_dir.mkdir()
    ra.run_one("Beauty", ra.RunSettings(experiment="exp"), log_dir)
    assert not any(arg.startswith("epochs=") for arg in calls[0])
    ra.run_one("Beauty", ra.RunSettings(epochs=60, experiment="exp"), log_dir)
    assert "epochs=60" in calls[1]
