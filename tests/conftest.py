"""Fixtures compartidos por los tests."""

import pytest

from credit_risk.data import generate_synthetic_dataset


@pytest.fixture(scope="session")
def dataset():
    """Dataset sintetico reutilizable en toda la sesion de tests."""
    return generate_synthetic_dataset(n_samples=800, seed=7)
