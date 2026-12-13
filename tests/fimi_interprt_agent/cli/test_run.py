"""`fimi-interprt-agent-run` records its config in the run directory."""

from hydra import compose, initialize_config_dir

from fimi_interprt_agent import paths
from fimi_interprt_agent.cli import run


def test_run_records_its_config_in_the_run_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=["run_name=t"])

    run.main(cfg)

    assert (tmp_path / "t" / "config.yaml").is_file()
