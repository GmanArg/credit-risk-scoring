"""Tests de la interfaz de linea de comandos."""

from typer.testing import CliRunner

from credit_risk.cli import app

runner = CliRunner()


def test_full_workflow(tmp_path):
    csv = tmp_path / "data.csv"
    model_file = tmp_path / "model.joblib"
    out = tmp_path / "scored.csv"

    assert runner.invoke(
        app, ["generate-sample", "--destination", str(csv)]
    ).exit_code == 0
    assert runner.invoke(
        app, ["train", "--data", str(csv), "--model", str(model_file)]
    ).exit_code == 0
    result = runner.invoke(
        app,
        ["predict", str(csv), "--model", str(model_file),
         "--output", str(out)],
    )
    assert result.exit_code == 0
    assert out.exists()


def test_predict_without_model_fails_gracefully(tmp_path):
    result = runner.invoke(
        app,
        ["predict", str(tmp_path / "x.csv"),
         "--model", str(tmp_path / "none.joblib")],
    )
    assert result.exit_code == 1
