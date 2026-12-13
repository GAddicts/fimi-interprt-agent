"""`fimi-interprt-agent-run` summarizes its signal into the run directory."""

import json

from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import run


def test_run_writes_summary_of_configured_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    overrides = ["run_name=t", "signal=constant", "signal.value=2.5", "samples=4"]
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=overrides)

    run.main(cfg)

    summary = json.loads((tmp_path / "t" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["count"], summary["mean"], summary["std"]) == (4, 2.5, 0.0)
