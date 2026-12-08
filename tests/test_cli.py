import subprocess
import sys

from hardest_game import __main__ as cli
from hardest_game.paths import PROJECT_ROOT


def test_help_runs_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "hardest_game", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    assert "usage:" in result.stdout
    assert "{human,train,play,models,plot}" in result.stdout


def test_models_reports_empty_and_populated_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "LOCAL_RUNS", tmp_path / "artifacts" / "local")

    assert cli.main(["models"]) == 0
    assert "No locally trained .pth checkpoints found" in capsys.readouterr().out

    checkpoint = cli.LOCAL_RUNS / "checkpoints" / "DQN_Level1.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()

    assert cli.main(["models"]) == 0
    assert capsys.readouterr().out.strip() == str(checkpoint.relative_to(tmp_path))


def test_plot_writes_png_outside_repo(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "figures" / "training.png"

    assert cli.main(["plot", "artifacts/results/DQN_Level1_results.json", str(output)]) == 0
    assert "Plot saved to" in capsys.readouterr().out
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
