"""Fixtures compartidas de las pruebas del API."""

from collections.abc import Iterator
import json
from typing import Any

from fastapi.testclient import TestClient
import joblib
import pytest

from app.config import (
    EXAMPLE_MULTIPLE_ROWS_PATH,
    EXAMPLE_ONE_ROW_PATH,
    MODEL_PATH,
)
from app.main import app


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    """Cliente con el lifespan activo (el modelo se carga una vez)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def one_row() -> dict[str, Any]:
    """Ejemplo de una fila real del mes 34, sin nulls."""
    with open(EXAMPLE_ONE_ROW_PATH, encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture
def rows() -> list[dict[str, Any]]:
    """Tres filas reales del mes 34; la última trae nulls."""
    with open(EXAMPLE_MULTIPLE_ROWS_PATH, encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture(scope="session")
def original_pipeline() -> Any:
    """``full_pipeline.pkl`` cargado directamente con joblib."""
    return joblib.load(MODEL_PATH)
