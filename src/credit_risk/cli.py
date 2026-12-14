"""Interfaz de linea de comandos del scoring de riesgo crediticio."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from credit_risk import data, model
from credit_risk.config import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH
from credit_risk.exceptions import CreditRiskError

app = typer.Typer(
    help="Scoring de riesgo crediticio: entrena y predice probabilidad "
    "de mora.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

_RISK_COLORS = {"BAJO": "green", "MEDIO": "yellow", "ALTO": "red"}


@contextmanager
def _handled_errors() -> Iterator[None]:
    """Mostrar errores esperados de forma amigable y salir con codigo 1."""
    try:
        yield
    except CreditRiskError as error:
        console.print(f"[bold red]Error:[/] {error}")
        raise typer.Exit(code=1) from error


@app.callback()
def main(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Mostrar logs detallados.")
    ] = False,
) -> None:
    """Configurar el nivel de logging global."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command("download-data")
def download_data(
    destination: Annotated[Path, typer.Option(help="CSV de salida.")]
    = DEFAULT_DATA_PATH,
) -> None:
    """Descargar el dataset German Credit desde UCI."""
    with _handled_errors():
        path = data.download_german_credit(destination)
    console.print(f"[green]Dataset guardado en[/] {path}")


@app.command("generate-sample")
def generate_sample(
    destination: Annotated[Path, typer.Option(help="CSV de salida.")]
    = DEFAULT_DATA_PATH,
    rows: Annotated[int, typer.Option(min=100, help="Cantidad de filas.")]
    = 1000,
) -> None:
    """Generar un dataset sintetico para probar sin Internet."""
    frame = data.generate_synthetic_dataset(rows)
    path = data.save_dataset(frame, destination)
    console.print(f"[green]Dataset sintetico guardado en[/] {path}")


@app.command()
def train(
    data_path: Annotated[Path, typer.Option("--data", help="CSV de entrada.")]
    = DEFAULT_DATA_PATH,
    model_path: Annotated[Path, typer.Option("--model", help="Modelo.")]
    = DEFAULT_MODEL_PATH,
) -> None:
    """Entrenar el modelo, mostrar sus metricas y guardarlo."""
    with _handled_errors():
        pipeline, report = model.train(data.load_dataset(data_path))
        model.save_model(pipeline, model_path)

    table = Table(title="Evaluacion sobre datos de prueba")
    table.add_column("Metrica")
    table.add_column("Valor", justify="right")
    table.add_row("ROC AUC", f"{report.roc_auc:.3f}")
    table.add_row("Exactitud", f"{report.accuracy:.3f}")
    console.print(table)
    console.print(report.details)
    console.print(f"[green]Modelo guardado en[/] {model_path}")


@app.command()
def predict(
    input_path: Annotated[
        Path, typer.Argument(help="CSV con los clientes a evaluar.")
    ],
    model_path: Annotated[Path, typer.Option("--model", help="Modelo.")]
    = DEFAULT_MODEL_PATH,
    output: Annotated[
        Optional[Path], typer.Option(help="CSV de salida (opcional).")
    ] = None,
) -> None:
    """Calcular la probabilidad de mora y la categoria de riesgo."""
    with _handled_errors():
        pipeline = model.load_model(model_path)
        result = model.predict(pipeline, data.load_dataset(input_path))

    table = Table(title="Primeros 10 clientes")
    for column in ("cliente", "probabilidad de mora", "riesgo"):
        table.add_column(column)
    for index, row in result.head(10).iterrows():
        color = _RISK_COLORS[row["risk_category"]]
        table.add_row(
            str(index),
            f"{row['default_probability']:.1%}",
            f"[{color}]{row['risk_category']}[/]",
        )
    console.print(table)

    if output is not None:
        data.save_dataset(result, output)
        console.print(f"[green]Resultados guardados en[/] {output}")


if __name__ == "__main__":
    app()
