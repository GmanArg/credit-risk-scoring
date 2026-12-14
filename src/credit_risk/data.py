"""Obtencion, lectura y generacion de datasets de credito."""

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from credit_risk.config import (
    CATEGORICAL_FEATURES,
    DATA_URL,
    NUMERIC_FEATURES,
    RAW_COLUMNS,
    TARGET,
)
from credit_risk.exceptions import DataError

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 30


def download_german_credit(destination: Path, url: str = DATA_URL) -> Path:
    """Descargar el dataset German Credit y guardarlo como CSV.

    El archivo original usa 1 (pagador) y 2 (moroso); se convierte a
    0 y 1 para que la clase positiva sea el incumplimiento.

    Args:
        destination: Ruta del CSV de salida.
        url: URL del archivo ``german.data``.

    Returns:
        La ruta del archivo guardado.

    Raises:
        DataError: Si falla la descarga o el contenido no es valido.
    """
    logger.info("Descargando dataset desde %s", url)
    try:
        response = requests.get(url, timeout=_REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        frame = pd.read_csv(
            io.StringIO(response.text),
            sep=r"\s+",
            header=None,
            names=list(RAW_COLUMNS),
        )
    except (requests.RequestException, pd.errors.ParserError) as error:
        raise DataError(f"No se pudo descargar el dataset: {error}") from error

    frame[TARGET] = frame[TARGET].map({1: 0, 2: 1})
    return _save(frame, destination)


def load_dataset(path: Path) -> pd.DataFrame:
    """Leer un dataset desde un CSV.

    Args:
        path: Ruta del archivo CSV.

    Returns:
        El contenido del archivo como DataFrame.

    Raises:
        DataError: Si el archivo no existe o esta vacio.
    """
    if not path.exists():
        raise DataError(
            f"No existe el archivo '{path}'. Ejecute 'download-data' "
            "o 'generate-sample' primero."
        )
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as error:
        raise DataError(f"El archivo '{path}' esta vacio.") from error


def generate_synthetic_dataset(
    n_samples: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Generar un dataset sintetico con la estructura de German Credit.

    Util para probar el programa sin conexion a Internet. La probabilidad
    de mora aumenta con el plazo y el monto, y disminuye con la edad.

    Args:
        n_samples: Cantidad de clientes a generar.
        seed: Semilla para reproducibilidad.

    Returns:
        DataFrame con las features y la columna objetivo.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "duration_months": rng.integers(6, 61, n_samples),
        "credit_amount": rng.integers(300, 15000, n_samples),
        "installment_rate": rng.integers(1, 5, n_samples),
        "residence_since": rng.integers(1, 5, n_samples),
        "age": rng.integers(19, 76, n_samples),
        "existing_credits": rng.integers(1, 5, n_samples),
        "people_liable": rng.integers(1, 3, n_samples),
    })
    for name in CATEGORICAL_FEATURES:
        frame[name] = rng.choice(["X1", "X2", "X3"], n_samples)
    frame["status_checking"] = rng.choice(
        ["A11", "A12", "A13", "A14"], n_samples
    )

    logit = (
        -3.2
        + 0.04 * (frame["duration_months"] - 20)
        + 0.0003 * (frame["credit_amount"] - 3000)
        - 0.02 * (frame["age"] - 35)
        + 0.9 * frame["status_checking"].isin(["A11", "A12"])
    )
    probability = 1 / (1 + np.exp(-logit))
    frame[TARGET] = (rng.random(n_samples) < probability).astype(int)
    return frame[list(NUMERIC_FEATURES + CATEGORICAL_FEATURES) + [TARGET]]


def save_dataset(frame: pd.DataFrame, destination: Path) -> Path:
    """Guardar un DataFrame como CSV creando las carpetas necesarias.

    Args:
        frame: Datos a guardar.
        destination: Ruta del CSV de salida.

    Returns:
        La ruta del archivo guardado.
    """
    return _save(frame, destination)


def _save(frame: pd.DataFrame, destination: Path) -> Path:
    """Escribir el CSV y devolver su ruta."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    logger.info("Dataset guardado en %s (%d filas)", destination, len(frame))
    return destination
