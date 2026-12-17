"""Modelos Pydantic de entrada y salida del API.

Decisión de validación: el modelo de entrada usa modo estricto
(``strict=True``). Así, un texto en una columna numérica (``"abc"`` o
``"3"``), un booleano o un decimal en una columna entera (``2.0``)
responden 422 en lugar de convertirse en silencio. Las columnas decimales
sí aceptan enteros (``3`` se toma como ``3.0``). Tampoco se aceptan
``NaN`` ni infinitos: un valor faltante se envía como ``null``.

Todas las columnas son obligatorias (sin valor por defecto); las que
``data/input_schema.json`` marca con ``admite_null`` aceptan ``null`` y el
pipeline las imputa. Las columnas adicionales se ignoran.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.config import EXAMPLE_MULTIPLE_ROWS_PATH, EXAMPLE_ONE_ROW_PATH


def load_json(path: Any) -> Any:
    """Lee un archivo JSON en UTF-8.

    Args:
        path: Ruta del archivo.

    Returns:
        Contenido del archivo.
    """
    with open(path, encoding="utf-8") as file:
        return json.load(file)


EXAMPLE_ONE_ROW: dict[str, Any] = load_json(EXAMPLE_ONE_ROW_PATH)
EXAMPLE_MULTIPLE_ROWS: list[dict[str, Any]] = load_json(
    EXAMPLE_MULTIPLE_ROWS_PATH)

PAIR = "Unidades vendidas del par tienda-producto hace {} mes(es)."
ITEM = "Media de unidades por tienda del producto hace {} mes(es)."
SHOP = "Media de unidades por producto de la tienda hace {} mes(es)."
CAT = "Media de unidades de la categoría principal hace {} mes(es)."
SHOPCAT = ("Media de unidades de la tienda en la categoría principal hace "
           "{} mes(es).")


class PredictionInput(BaseModel):
    """Una fila de entrada de ``full_pipeline.pkl`` (par tienda-producto).

    Las columnas y su orden son los de ``data/input_schema.json``.
    """

    model_config = ConfigDict(
        strict=True,
        extra="ignore",
        allow_inf_nan=False,
        json_schema_extra={"examples": [EXAMPLE_ONE_ROW]},
    )

    pair_lag_1: float | None = Field(description=PAIR.format(1))
    pair_lag_2: float | None = Field(description=PAIR.format(2))
    pair_lag_3: float | None = Field(description=PAIR.format(3))
    pair_lag_6: float | None = Field(description=PAIR.format(6))
    pair_lag_12: float | None = Field(description=PAIR.format(12))
    item_lag_1: float | None = Field(description=ITEM.format(1))
    item_lag_2: float | None = Field(description=ITEM.format(2))
    item_lag_3: float | None = Field(description=ITEM.format(3))
    shop_lag_1: float | None = Field(description=SHOP.format(1))
    shop_lag_12: float | None = Field(description=SHOP.format(12))
    cat_lag_1: float = Field(description=CAT.format(1))
    cat_lag_12: float = Field(description=CAT.format(12))
    shopcat_lag_1: float | None = Field(description=SHOPCAT.format(1))
    shopcat_lag_12: float | None = Field(description=SHOPCAT.format(12))
    item_price_mean: float | None = Field(
        description="Precio medio histórico del producto.")
    months_since_last_sale: float | None = Field(
        description="Meses desde la última venta del par.")
    item_age: int = Field(
        description="Meses desde la primera venta del producto.")
    shop_age: int = Field(
        description="Meses desde la primera venta de la tienda.")
    month: int = Field(description="Mes del año que se predice (1-12).")
    shop_id: int = Field(description="ID de la tienda.")
    item_category_id: int = Field(
        description="ID de la subcategoría del producto.")


FEATURES: list[str] = list(PredictionInput.model_fields)


class PredictionResponse(BaseModel):
    """Respuesta de ``/predict_one_row``."""

    uuid: str = Field(description="Identificador único de la solicitud.")
    item_cnt_month: float = Field(
        description="Unidades estimadas del mes, redondeadas a 2 decimales.")
    timestamp: str = Field(
        description="Fecha y hora de la solicitud (YYYY-MM-DD HH:MM:SS).")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "uuid": "d52a0ebc-db86-4a21-85a2-a0028d111b5d",
        "item_cnt_month": 4.04,
        "timestamp": "2026-12-17 20:10:36",
    }]})


class RowPrediction(BaseModel):
    """Resultado de una fila en ``/predict_multiple_rows``."""

    indice: int = Field(description="Posición de la fila (desde 0).")
    uuid: str = Field(description="Identificador único de la fila.")
    item_cnt_month: float | None = Field(
        description="Unidades estimadas; null si la fila es inválida.")
    timestamp: str = Field(description="Fecha y hora del lote.")
    error: str | None = Field(
        description="Motivo por el que la fila no se predijo, o null.")


class HealthResponse(BaseModel):
    """Respuesta de ``/health``."""

    estado: str = Field(description="'ok' si el modelo está cargado.")
    modelo_cargado: bool
    version_scikit_learn: str
    fecha_carga: str | None = Field(
        description="Fecha y hora de carga del modelo.")


ERROR_MESSAGES = {
    "missing": "falta la columna obligatoria (puede enviarse con null)",
    "float_type": "debe ser un número",
    "int_type": "debe ser un número entero",
    "finite_number": "debe ser un número finito (use null si falta)",
    "model_type": "la fila debe ser un objeto JSON",
    "model_attributes_type": "la fila debe ser un objeto JSON",
    "dict_type": "la fila debe ser un objeto JSON",
    "list_type": "el cuerpo debe ser un arreglo JSON de filas",
    "too_short": "el arreglo debe tener al menos 1 fila",
    "too_long": "el arreglo admite como máximo 1,000 filas",
    "json_invalid": "el cuerpo no es un JSON válido",
}


def error_message(error: dict[str, Any]) -> str:
    """Traduce un error de Pydantic a un mensaje en español.

    Args:
        error: Un elemento de ``ValidationError.errors()``.

    Returns:
        Mensaje con la causa; si el valor es null en una columna que no lo
        admite, lo indica.
    """
    kind = error.get("type", "")
    message = ERROR_MESSAGES.get(kind, error.get("msg", "valor inválido"))
    if kind in ("float_type", "int_type"):
        value = error.get("input")
        if value is None:
            message += "; esta columna no admite null"
        else:
            message += f" (se recibió {type(value).__name__}: {value!r})"
    return message


def error_location(error: dict[str, Any], default: str = "cuerpo") -> str:
    """Nombre de la columna donde ocurrió un error.

    Args:
        error: Un elemento de ``ValidationError.errors()``.
        default: Nombre que se usa si el error no es de una columna.

    Returns:
        Columna o ruta del error.
    """
    loc = [str(part) for part in error.get("loc", ()) if part != "body"]
    return ".".join(loc) or default


def describe_errors(errors: list[dict[str, Any]]) -> str:
    """Resume los errores de validación de una fila en una sola línea.

    Las columnas faltantes se agrupan en un solo mensaje.

    Args:
        errors: Salida de ``ValidationError.errors()`` de una fila.

    Returns:
        Errores separados por ``;`` con el formato ``columna: motivo``.
    """
    missing = [error_location(e) for e in errors if e["type"] == "missing"]
    parts = [f"{error_location(e, 'fila')}: {error_message(e)}"
             for e in errors if e["type"] != "missing"]
    if missing:
        parts.insert(0, "faltan columnas obligatorias (pueden enviarse "
                        f"con null): {', '.join(missing)}")
    return "; ".join(parts)
