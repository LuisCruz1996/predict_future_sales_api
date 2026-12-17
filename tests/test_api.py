"""Pruebas de los endpoints del API."""

from datetime import datetime
import json
from typing import Any
import uuid

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from app.config import (
    INPUT_SCHEMA_PATH,
    LOG_FILE,
    MAX_ROWS,
    TIMESTAMP_FORMAT,
)
from app.schemas import FEATURES, PredictionInput

ONE = "/predict_one_row"
MANY = "/predict_multiple_rows"


def assert_prediction(body: dict[str, Any]) -> None:
    """Verifica el formato de una respuesta de predicción válida."""
    uuid.UUID(body["uuid"])
    datetime.strptime(body["timestamp"], TIMESTAMP_FORMAT)
    value = body["item_cnt_month"]
    assert isinstance(value, float)
    assert 0 <= value <= 20
    assert value == round(value, 2)


# ----------------------------------------------------------------- esquema
def test_esquema_pydantic_coincide_con_input_schema() -> None:
    with open(INPUT_SCHEMA_PATH, encoding="utf-8") as file:
        schema = json.load(file)
    assert FEATURES == schema["orden_columnas"]
    for column in schema["columnas"]:
        field = PredictionInput.model_fields[column["nombre"]]
        accepts_null = type(None) in getattr(
            field.annotation, "__args__", ())
        assert accepts_null == column["admite_null"], column["nombre"]
        assert field.is_required()


# ------------------------------------------------------------------ health
def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["estado"] == "ok"
    assert body["modelo_cargado"] is True
    assert body["version_scikit_learn"] == "1.9.1"
    datetime.strptime(body["fecha_carga"], TIMESTAMP_FORMAT)


# --------------------------------------------------------------- una fila
def test_una_fila_valida(client: TestClient,
                         one_row: dict[str, Any]) -> None:
    response = client.post(ONE, json=one_row)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"uuid", "item_cnt_month", "timestamp"}
    assert_prediction(body)


def test_una_fila_con_nulls(client: TestClient,
                            rows: list[dict[str, Any]]) -> None:
    row_with_nulls = rows[2]
    assert any(value is None for value in row_with_nulls.values())
    response = client.post(ONE, json=row_with_nulls)
    assert response.status_code == 200
    assert_prediction(response.json())


def test_columna_faltante_422(client: TestClient,
                              one_row: dict[str, Any]) -> None:
    del one_row["pair_lag_1"]
    response = client.post(ONE, json=one_row)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["columna"] == "pair_lag_1"
    assert detail[0]["tipo"] == "missing"


@pytest.mark.parametrize(("column", "value"), [
    ("pair_lag_1", "abc"),
    ("pair_lag_1", "3"),
    ("item_price_mean", True),
    ("shop_id", "abc"),
    ("shop_id", "55"),
    ("month", 11.0),
])
def test_texto_en_columna_numerica_422(client: TestClient,
                                       one_row: dict[str, Any],
                                       column: str, value: Any) -> None:
    response = client.post(ONE, json={**one_row, column: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["columna"] == column


def test_null_en_columna_que_no_lo_admite_422(
        client: TestClient, one_row: dict[str, Any]) -> None:
    response = client.post(ONE, json={**one_row, "shop_id": None})
    assert response.status_code == 422
    assert "no admite null" in response.json()["detail"][0]["motivo"]


def test_columnas_extra_ignoradas(client: TestClient,
                                  one_row: dict[str, Any]) -> None:
    base = client.post(ONE, json=one_row).json()
    extra = client.post(ONE, json={**one_row, "item_id": 2252,
                                   "comentario": "texto"})
    assert extra.status_code == 200
    assert extra.json()["item_cnt_month"] == base["item_cnt_month"]


# --------------------------------------------------------------- varias
def test_lote_valido(client: TestClient,
                     rows: list[dict[str, Any]]) -> None:
    response = client.post(MANY, json=rows)
    assert response.status_code == 200
    body = response.json()
    assert [r["indice"] for r in body] == list(range(len(rows)))
    assert len({r["timestamp"] for r in body}) == 1
    assert len({r["uuid"] for r in body}) == len(rows)
    for result in body:
        assert result["error"] is None
        assert_prediction(result)


def test_lote_con_fila_invalida_en_medio(
        client: TestClient, rows: list[dict[str, Any]]) -> None:
    invalid = {**rows[1], "pair_lag_1": "abc"}
    batch = [rows[0], invalid, rows[2]]
    body = client.post(MANY, json=batch).json()
    assert body[1]["item_cnt_month"] is None
    assert "pair_lag_1" in body[1]["error"]
    expected = client.post(MANY, json=[rows[0], rows[2]]).json()
    assert body[0]["item_cnt_month"] == expected[0]["item_cnt_month"]
    assert body[2]["item_cnt_month"] == expected[1]["item_cnt_month"]
    assert body[0]["error"] is None and body[2]["error"] is None


def test_lote_con_fila_que_no_es_objeto(
        client: TestClient, rows: list[dict[str, Any]]) -> None:
    body = client.post(MANY, json=[rows[0], 5]).json()
    assert body[0]["error"] is None
    assert body[1]["item_cnt_month"] is None
    assert "objeto JSON" in body[1]["error"]


@pytest.mark.parametrize("payload", [[], "no es un arreglo", {"a": 1}])
def test_lote_vacio_o_no_arreglo_422(client: TestClient,
                                     payload: Any) -> None:
    assert client.post(MANY, json=payload).status_code == 422


def test_lote_de_1001_filas_422(client: TestClient,
                                one_row: dict[str, Any]) -> None:
    response = client.post(MANY, json=[one_row] * (MAX_ROWS + 1))
    assert response.status_code == 422
    assert "1,000" in response.json()["detail"][0]["motivo"]


def test_lote_de_1000_filas(client: TestClient,
                            one_row: dict[str, Any]) -> None:
    response = client.post(MANY, json=[one_row] * MAX_ROWS)
    assert response.status_code == 200
    assert len(response.json()) == MAX_ROWS


# ----------------------------------------------- coincidencia con el .pkl
def test_predicciones_coinciden_con_pipeline_original(
        client: TestClient, original_pipeline: Any,
        rows: list[dict[str, Any]]) -> None:
    expected = original_pipeline.predict(pd.DataFrame(rows)[FEATURES])
    batch = client.post(MANY, json=rows).json()
    singles = [client.post(ONE, json=row).json() for row in rows]
    np.testing.assert_allclose(
        [r["item_cnt_month"] for r in batch], expected, atol=0.005)
    np.testing.assert_allclose(
        [r["item_cnt_month"] for r in singles], expected, atol=0.005)


# ------------------------------------------------------- errores y logs
class _NanPipeline:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), np.nan)


def test_valor_no_numerico_500(client: TestClient,
                               one_row: dict[str, Any],
                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client.app.state.model, "pipeline",
                        _NanPipeline())
    response = client.post(ONE, json=one_row)
    assert response.status_code == 500
    assert "no numérico o infinito" in response.json()["detail"]


def test_log_registra_solicitud_y_advertencias(
        client: TestClient, one_row: dict[str, Any]) -> None:
    row = {**one_row, "shop_id": 0, "pair_lag_2": None}
    request_id = client.post(ONE, json=row).json()["uuid"]
    lines = [line for line in LOG_FILE.read_text(encoding="utf-8")
             .splitlines() if request_id in line]
    assert any("endpoint=POST /predict_one_row filas=1 estado=200" in line
               for line in lines)
    assert any("unifica con 57" in line for line in lines)
    assert any("imputará: pair_lag_2" in line for line in lines)
