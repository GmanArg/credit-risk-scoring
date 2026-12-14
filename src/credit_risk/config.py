"""Constantes de configuracion del proyecto.

Centralizar los valores aca evita "numeros magicos" repartidos por el
codigo y permite ajustar el comportamiento en un solo lugar.
"""

from pathlib import Path

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)
DEFAULT_DATA_PATH = Path("data/german.csv")
DEFAULT_MODEL_PATH = Path("models/credit_model.joblib")

TARGET = "default"  # 0 = pagador, 1 = moroso

# Orden de columnas del archivo original german.data (sin encabezado).
RAW_COLUMNS = (
    "status_checking", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings", "employment_since", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing", "existing_credits",
    "job", "people_liable", "telephone", "foreign_worker", TARGET,
)

NUMERIC_FEATURES = (
    "duration_months", "credit_amount", "installment_rate",
    "residence_since", "age", "existing_credits", "people_liable",
)

# Se excluyen a proposito "personal_status_sex" y "foreign_worker":
# son atributos sensibles que no deben influir en una decision crediticia.
CATEGORICAL_FEATURES = (
    "status_checking", "credit_history", "purpose", "savings",
    "employment_since", "other_debtors", "property",
    "other_installment_plans", "housing", "job", "telephone",
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Umbrales de probabilidad de incumplimiento para clasificar el riesgo.
RISK_THRESHOLDS = (0.30, 0.60)
RISK_LABELS = ("BAJO", "MEDIO", "ALTO")

RANDOM_STATE = 42
TEST_SIZE = 0.2
