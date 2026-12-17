"""Detección de advertencias de entrada y de predicción.

El API no rechaza valores raros: los registra como advertencias en el log
y responde igual. Tampoco valida la coherencia entre columnas (eso le
corresponde a la web app).
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from app.config import (
    INPUT_SCHEMA_PATH,
    PREDICTION_PERCENTILE_KEY,
    TRAINING_CATEGORIES_PATH,
)
from app.schemas import FEATURES, PredictionInput


@dataclass(frozen=True)
class TrainingReference:
    """Valores vistos en entrenamiento (meses 12-33).

    Attributes:
        shops: Tiendas vistas en entrenamiento.
        excluded_shops: Tiendas excluidas del entrenamiento.
        unified_shops: Tiendas duplicadas y su ID unificado.
        subcategories: Subcategorías vistas en entrenamiento.
        valid_months: Meses del año válidos.
        ranges: Rango ``(mínimo, máximo)`` de cada columna numérica.
        max_prediction: Límite superior de la predicción.
        high_prediction: Percentil alto de las predicciones del mes 34.
    """

    shops: frozenset[int]
    excluded_shops: frozenset[int]
    unified_shops: dict[int, int]
    subcategories: frozenset[int]
    valid_months: frozenset[int]
    ranges: dict[str, tuple[float, float]]
    max_prediction: float
    high_prediction: float


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_reference(schema_path: Path = INPUT_SCHEMA_PATH,
                   categories_path: Path = TRAINING_CATEGORIES_PATH
                   ) -> TrainingReference:
    """Lee los valores de entrenamiento de los JSON de ``data/``.

    Args:
        schema_path: Ruta de ``input_schema.json``.
        categories_path: Ruta de ``training_categories.json``.

    Returns:
        Referencia para las advertencias.
    """
    schema = _read_json(schema_path)
    categories = _read_json(categories_path)
    columns = {c["nombre"]: c for c in schema["columnas"]}
    prediction = categories["rango_prediccion"]
    return TrainingReference(
        shops=frozenset(categories["tiendas"]),
        excluded_shops=frozenset(
            categories["tiendas_excluidas_del_entrenamiento"]),
        unified_shops={int(k): v for k, v
                       in categories["unificacion_tiendas"].items()},
        subcategories=frozenset(categories["subcategorias"]),
        valid_months=frozenset(columns["month"]["valores_validos"]),
        ranges={name: (c["minimo"], c["maximo"])
                for name, c in columns.items() if "minimo" in c},
        max_prediction=prediction["maximo"],
        high_prediction=prediction["predicciones_mes_34"][
            PREDICTION_PERCENTILE_KEY],
    )


def input_warnings(row: PredictionInput,
                   reference: TrainingReference) -> list[str]:
    """Advertencias de una fila de entrada.

    Detecta IDs no vistos en entrenamiento, valores fuera del rango de
    entrenamiento y columnas en null que el pipeline imputará.

    Args:
        row: Fila validada.
        reference: Valores de entrenamiento.

    Returns:
        Mensajes de advertencia (vacío si no hay).
    """
    messages = []
    shop = row.shop_id
    if shop in reference.unified_shops:
        messages.append(f"shop_id={shop} es una tienda duplicada; el "
                        f"pipeline la unifica con "
                        f"{reference.unified_shops[shop]}")
    elif shop in reference.excluded_shops:
        messages.append(f"shop_id={shop} se excluyó del entrenamiento")
    elif shop not in reference.shops:
        messages.append(f"shop_id={shop} no visto en entrenamiento")
    if row.item_category_id not in reference.subcategories:
        messages.append(f"item_category_id={row.item_category_id} no "
                        "visto en entrenamiento")
    if row.month not in reference.valid_months:
        messages.append(f"month={row.month} fuera de los meses 1-12")

    values = row.model_dump()
    for name, (low, high) in reference.ranges.items():
        value = values[name]
        if value is not None and not low <= value <= high:
            messages.append(f"{name}={value} fuera del rango de "
                            f"entrenamiento [{low}, {high}]")

    nulls = [name for name in FEATURES if values[name] is None]
    if nulls:
        messages.append("columnas en null que el pipeline imputará: "
                        + ", ".join(nulls))
    return messages


def prediction_warnings(value: float,
                        reference: TrainingReference) -> list[str]:
    """Advertencias de una predicción fuera del rango esperado.

    Args:
        value: Predicción sin redondear.
        reference: Valores de entrenamiento.

    Returns:
        Mensajes de advertencia (vacío si no hay).
    """
    if value >= reference.max_prediction:
        message = ("predicción saturada en el límite superior "
                   f"({reference.max_prediction:g})")
        return [message]
    if value > reference.high_prediction:
        message = (f"predicción {value:.2f} por encima del percentil "
                   f"{PREDICTION_PERCENTILE_KEY[1:]} de las predicciones "
                   f"del mes 34 ({reference.high_prediction:.2f})")
        return [message]
    return []
