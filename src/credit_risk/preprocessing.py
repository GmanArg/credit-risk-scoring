"""Preparacion de datos: validacion y transformaciones."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)
from credit_risk.exceptions import DataError


def validate_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Verificar que el DataFrame contenga las columnas requeridas.

    Args:
        frame: Datos a validar.
        required: Nombres de columnas obligatorias.

    Raises:
        DataError: Si falta alguna columna.
    """
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise DataError(f"Faltan columnas: {', '.join(missing)}")


def split_features_target(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separar las variables predictoras de la variable objetivo.

    Args:
        frame: Dataset completo con la columna objetivo.

    Returns:
        Una tupla ``(X, y)``.

    Raises:
        DataError: Si faltan columnas requeridas.
    """
    validate_columns(frame, FEATURES + (TARGET,))
    return frame[list(FEATURES)], frame[TARGET]


def build_preprocessor() -> ColumnTransformer:
    """Construir el transformador de variables numericas y categoricas.

    Las numericas se imputan con la mediana y se estandarizan; las
    categoricas se imputan con la moda y se codifican con one-hot,
    ignorando categorias desconocidas al predecir.

    Returns:
        Un ``ColumnTransformer`` sin entrenar.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, list(NUMERIC_FEATURES)),
        ("cat", categorical, list(CATEGORICAL_FEATURES)),
    ])
