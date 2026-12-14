# Credit Risk Scoring

Programa de línea de comandos que estima la **probabilidad de que un cliente
no pague un crédito** y lo clasifica en riesgo **BAJO**, **MEDIO** o **ALTO**.
Usa regresión logística (interpretable y estándar en la industria) sobre el
dataset público [German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
de UCI.

> **Aviso:** proyecto educativo. Un modelo real de crédito requiere
> validación regulatoria, monitoreo y auditoría de sesgos.

## Características

- Pipeline de scikit-learn reproducible (imputación, escalado, one-hot).
- Evaluación con ROC AUC, exactitud, matriz de confusión y reporte por clase.
- Modelo persistido en disco para predecir sin reentrenar.
- Atributos sensibles (`personal_status_sex`, `foreign_worker`) **excluidos**
  de las variables predictoras.
- Modo sin conexión: generador de datos sintéticos.
- Errores esperados manejados con mensajes claros y código de salida 1.

## Requisitos

- Python 3.10 o superior

## Instalación (entorno virtual)

```bash
# 1. Crear y activar el entorno virtual
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows (PowerShell / CMD)

# 2. Instalar dependencias y el paquete
pip install -r requirements-dev.txt
pip install -e .
```

### Librerías externas

| Librería | Uso |
|----------|-----|
| `pandas`, `numpy` | Manejo de datos |
| `scikit-learn` | Modelo y métricas |
| `typer` | Interfaz de línea de comandos |
| `rich` | Salida formateada en terminal |
| `requests` | Descarga del dataset |
| `joblib` | Persistencia del modelo |

## Uso

```bash
# Obtener datos (reales o sintéticos)
credit-risk download-data
credit-risk generate-sample --rows 1000      # alternativa sin Internet

# Entrenar y evaluar
credit-risk train

# Evaluar clientes nuevos (el CSV debe tener las columnas de entrada)
credit-risk predict data/german.csv --output reports/scored.csv

# Logs detallados
credit-risk -v train
```

Todos los comandos aceptan `--help`. También se puede ejecutar como
`python -m credit_risk`.

### Categorías de riesgo

| Probabilidad de mora | Categoría |
|----------------------|-----------|
| menor a 30 % | BAJO |
| 30 % a menos de 60 % | MEDIO |
| 60 % o más | ALTO |

Los umbrales se ajustan en `src/credit_risk/config.py`.

## Estructura

```
credit-risk-scoring/
├── README.md
├── pyproject.toml
├── requirements.txt / requirements-dev.txt
├── src/credit_risk/
│   ├── config.py          # constantes y umbrales
│   ├── exceptions.py      # excepciones propias
│   ├── data.py            # descarga, lectura y datos sintéticos
│   ├── preprocessing.py   # validación y transformaciones
│   ├── model.py           # entrenamiento, evaluación y predicción
│   └── cli.py             # comandos de Typer
└── tests/
```

## Calidad de código

```bash
pytest          # tests unitarios y de integración
flake8 src tests   # cumplimiento de PEP 8
```

- Docstrings según PEP 257 en todos los módulos, clases y funciones.
- Código acorde a PEP 8 (verificado con flake8, líneas de hasta 79).
- Zen de Python: funciones cortas con una sola responsabilidad, constantes
  centralizadas, errores explícitos y sin lógica oculta.

## Limitaciones y mejoras posibles

- La edad sigue siendo una variable predictora; evaluar su uso según la
  normativa aplicable.
- Calibrar las probabilidades y los umbrales con costos reales de negocio.
- Comparar con modelos de árboles (por ejemplo, gradient boosting).
- Agregar explicabilidad por cliente (coeficientes o SHAP).
