"""Entrenamiento, evaluacion y uso del modelo de riesgo crediticio."""

import logging
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from credit_risk.config import (
    FEATURES,
    RANDOM_STATE,
    RISK_LABELS,
    RISK_THRESHOLDS,
    TEST_SIZE,
)
from credit_risk.exceptions import ModelNotFoundError
from credit_risk.preprocessing import (
    build_preprocessor,
    split_features_target,
    validate_columns,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationReport:
    """Metricas de desempeno del modelo sobre datos de prueba."""

    roc_auc: float
    accuracy: float
    confusion: list[list[int]]
    details: str


def build_pipeline() -> Pipeline:
    """Crear el pipeline completo: preprocesamiento + regresion logistica.

    Se usa ``class_weight="balanced"`` porque los morosos suelen ser
    minoria y, de otro modo, el modelo los ignoraria.

    Returns:
        Un ``Pipeline`` sin entrenar.
    """
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def train(frame: pd.DataFrame) -> tuple[Pipeline, EvaluationReport]:
    """Entrenar el modelo y evaluarlo con un conjunto de prueba.

    Args:
        frame: Dataset con features y columna objetivo.

    Returns:
        El pipeline entrenado y su reporte de evaluacion.
    """
    features, target = split_features_target(frame)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    logger.info("Modelo entrenado con %d registros", len(x_train))
    return pipeline, evaluate(pipeline, x_test, y_test)


def evaluate(
    pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
) -> EvaluationReport:
    """Calcular las metricas del modelo sobre datos no vistos.

    Args:
        pipeline: Modelo entrenado.
        features: Variables predictoras de prueba.
        target: Valores reales.

    Returns:
        Un ``EvaluationReport`` con AUC, exactitud y matriz de confusion.
    """
    probabilities = pipeline.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return EvaluationReport(
        roc_auc=float(roc_auc_score(target, probabilities)),
        accuracy=float(accuracy_score(target, predictions)),
        confusion=confusion_matrix(target, predictions).tolist(),
        details=classification_report(
            target, predictions, target_names=["pagador", "moroso"]
        ),
    )


def classify_risk(probability: float) -> str:
    """Traducir una probabilidad de mora a una categoria de riesgo.

    Args:
        probability: Probabilidad de incumplimiento entre 0 y 1.

    Returns:
        ``"BAJO"``, ``"MEDIO"`` o ``"ALTO"``.
    """
    return RISK_LABELS[bisect_right(RISK_THRESHOLDS, probability)]


def predict(pipeline: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """Calcular probabilidad y categoria de riesgo de nuevos clientes.

    Args:
        pipeline: Modelo entrenado.
        frame: Clientes con, al menos, las columnas de ``FEATURES``.

    Returns:
        Copia de los datos con ``default_probability`` y
        ``risk_category``.

    Raises:
        DataError: Si faltan columnas requeridas.
    """
    validate_columns(frame, FEATURES)
    result = frame.copy()
    result["default_probability"] = pipeline.predict_proba(
        frame[list(FEATURES)]
    )[:, 1].round(4)
    result["risk_category"] = result["default_probability"].map(classify_risk)
    return result


def save_model(pipeline: Pipeline, path: Path) -> Path:
    """Guardar el modelo entrenado en disco.

    Args:
        pipeline: Modelo a guardar.
        path: Ruta del archivo de salida.

    Returns:
        La ruta del archivo guardado.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Modelo guardado en %s", path)
    return path


def load_model(path: Path) -> Pipeline:
    """Cargar un modelo previamente guardado.

    Args:
        path: Ruta del archivo del modelo.

    Returns:
        El pipeline entrenado.

    Raises:
        ModelNotFoundError: Si el archivo no existe.
    """
    if not path.exists():
        raise ModelNotFoundError(
            f"No existe el modelo '{path}'. Ejecute 'train' primero."
        )
    return joblib.load(path)
