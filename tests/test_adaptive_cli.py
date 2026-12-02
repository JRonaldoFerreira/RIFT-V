import sys

import pytest

from riftv.cli import main
from riftv.experiment import Experiment


def test_cli_help_lists_both_workflows(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["riftv", "--help"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    text = capsys.readouterr().out
    for command in ["prepare", "run", "adaptive-audit", "adaptive-pilot", "adaptive-search", "adaptive-evaluate"]:
        assert command in text


def test_cli_adaptive_run_dir_and_dispatch(adaptive_fixture, monkeypatch, tmp_path):
    cfg, _, _ = adaptive_fixture
    out = tmp_path / "resume"
    called = []
    monkeypatch.setattr(Experiment, "adaptive_search", lambda self: called.append(self.out_dir))
    monkeypatch.setattr(sys, "argv", ["riftv", str(cfg._config_path), "--step", "adaptive-search", "--run-dir", str(out)])
    main()
    assert called == [out.resolve()]
