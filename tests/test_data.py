"""Tests de obtencion y lectura de datos."""

import pytest
import requests

from credit_risk import data
from credit_risk.config import RAW_COLUMNS, TARGET
from credit_risk.exceptions import DataError


def test_synthetic_dataset_is_reproducible():
    first = data.generate_synthetic_dataset(200, seed=1)
    second = data.generate_synthetic_dataset(200, seed=1)
    assert first.equals(second)
    assert set(first[TARGET].unique()) == {0, 1}


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(DataError):
        data.load_dataset(tmp_path / "missing.csv")


def test_save_and_load_roundtrip(dataset, tmp_path):
    path = data.save_dataset(dataset, tmp_path / "out" / "data.csv")
    assert len(data.load_dataset(path)) == len(dataset)


def test_download_converts_target(monkeypatch, tmp_path):
    row = " ".join(["A11"] * (len(RAW_COLUMNS) - 1) + ["2"])

    class FakeResponse:
        text = row + "\n"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        requests, "get", lambda *args, **kwargs: FakeResponse()
    )
    path = data.download_german_credit(tmp_path / "german.csv")
    assert data.load_dataset(path)[TARGET].tolist() == [1]


def test_download_network_failure_raises(monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("sin red")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(DataError):
        data.download_german_credit(tmp_path / "german.csv")
