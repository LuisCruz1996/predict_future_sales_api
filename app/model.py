"""Carga de ``full_pipeline.pkl`` y predicción."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.config import TIMESTAMP_FORMAT
from app.schemas import FEATURES, PredictionInput

INTEGER_FEATURES = [name for name, info in
                    PredictionInput.model_fields.items()
                    if info.annotation is int]
FLOAT_FEATURES = [name for name in FEATURES
                  if name not in INTEGER_FEATURES]


class PredictionError(RuntimeError):
    """El modelo devolvió un valor no numérico o infinito."""


@dataclass
class PredictionModel:
    """Pipeline cargado en memoria con sus metadatos.

    Attributes:
        pipeline: Pipeline de scikit-learn (preprocesamiento y modelo).
        path: Ruta del archivo ``.pkl``.
        loaded_at: Fecha y hora de carga.
        sklearn_version: Versión de scikit-learn del entorno.
    """

    pipeline: Any
    path: Path
    loaded_at: datetime = field(default_factory=datetime.now)
    sklearn_version: str = sklearn.__version__

    @property
    def loaded_at_text(self) -> str:
        """Fecha de carga con el formato del API."""
        return self.loaded_at.strftime(TIMESTAMP_FORMAT)

    def predict(self, rows: list[PredictionInput]) -> np.ndarray:
        """Predice item_cnt_month de varias filas en un solo llamado.

        Args:
            rows: Filas validadas.

        Returns:
            Una predicción por fila, en el mismo orden.

        Raises:
            PredictionError: Si alguna predicción no es un número finito.
        """
        predictions = np.asarray(
            self.pipeline.predict(to_frame(rows)), dtype="float64")
        invalid = np.flatnonzero(~np.isfinite(predictions))
        if invalid.size:
            raise PredictionError(
                "El modelo devolvió un valor no numérico o infinito para "
                f"la(s) fila(s) {invalid.tolist()}")
        return predictions


def to_frame(rows: list[PredictionInput]) -> pd.DataFrame:
    """Convierte las filas validadas en el DataFrame que espera el pipeline.

    Args:
        rows: Filas validadas.

    Returns:
        DataFrame con las columnas en el orden del entrenamiento; los null
        quedan como NaN para que el pipeline los impute.
    """
    frame = pd.DataFrame([row.model_dump() for row in rows],
                         columns=FEATURES)
    frame[FLOAT_FEATURES] = frame[FLOAT_FEATURES].astype("float64")
    frame[INTEGER_FEATURES] = frame[INTEGER_FEATURES].astype("int64")
    return frame


def load_model(path: Path) -> PredictionModel:
    """Carga el pipeline completo desde disco.

    Args:
        path: Ruta de ``full_pipeline.pkl``.

    Returns:
        Modelo listo para predecir.

    Raises:
        FileNotFoundError: Si el archivo no existe.
    """
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    return PredictionModel(pipeline=joblib.load(path), path=path)
