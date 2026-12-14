"""Tests del modelo de riesgo crediticio."""

import pytest

from credit_risk import model
from credit_risk.exceptions import DataError, ModelNotFoundError


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.00, "BAJO"),
        (0.29, "BAJO"),
        (0.30, "MEDIO"),
        (0.59, "MEDIO"),
        (0.60, "ALTO"),
        (1.00, "ALTO"),
    ],
)
def test_classify_risk_thresholds(probability, expected):
    assert model.classify_risk(probability) == expected


def test_train_beats_random_guessing(dataset):
    _, report = model.train(dataset)
    assert report.roc_auc > 0.65


def test_predict_adds_expected_columns(dataset):
    pipeline, _ = model.train(dataset)
    result = model.predict(pipeline, dataset.head(20))
    assert len(result) == 20
    assert result["default_probability"].between(0, 1).all()
    assert set(result["risk_category"]) <= {"BAJO", "MEDIO", "ALTO"}


def test_predict_rejects_missing_columns(dataset):
    pipeline, _ = model.train(dataset)
    with pytest.raises(DataError):
        model.predict(pipeline, dataset[["age"]])


def test_save_and_load_roundtrip(dataset, tmp_path):
    pipeline, _ = model.train(dataset)
    path = model.save_model(pipeline, tmp_path / "sub" / "model.joblib")
    loaded = model.load_model(path)
    original = model.predict(pipeline, dataset.head(5))
    restored = model.predict(loaded, dataset.head(5))
    assert original["default_probability"].equals(
        restored["default_probability"]
    )


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        model.load_model(tmp_path / "nope.joblib")
