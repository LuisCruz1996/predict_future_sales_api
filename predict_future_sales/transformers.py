# Copia de predict_future_sales/transformers.py del repositorio de
# investigación (github.com/LuisCruz1996/predict_future_sales), commit
# 00e6255 "Notebook 04: entrenamiento y selección de modelos". Se conserva
# la misma ruta de módulo para que joblib cargue full_pipeline.pkl.
# No modificar: las clases deben ser idénticas a las del entrenamiento.

"""Transformadores propios del pipeline de preprocesamiento.

Se definen en el módulo (no en los notebooks) para que el pipeline serializado con joblib pueda cargarse
desde cualquier proceso que importe ``predict_future_sales``. Todos aceptan y devuelven DataFrames y
exponen ``get_feature_names_out`` para funcionar con ``set_output(transform="pandas")``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted


def _as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


class Mapper(BaseEstimator, TransformerMixin):
    """Reemplaza valores o crea columnas nuevas a partir de diccionarios de mapeo.

    Parámetros:

    mappings : dict[str, dict], opcional
        Para cada columna, un diccionario ``{valor_original: valor_nuevo}`` que se aplica en la propia
        columna (por ejemplo, la unificación de tiendas ``{0: 57, 1: 58, 11: 10}``).
    derived : dict[str, tuple[str, dict]], opcional
        Columnas nuevas ``{columna_nueva: (columna_origen, mapeo)}`` (por ejemplo, ``ciudad`` a partir de
        ``shop_id``). Si la columna nueva ya existe, se sobrescribe.
    unknown : "keep" o valor, por defecto "keep"
        Qué hacer con los valores que no están en el mapeo. Con ``"keep"`` se conserva el valor original en
        ``mappings`` y se deja NaN en ``derived`` (para que lo trate el imputador siguiente); con cualquier
        otro valor, se usa ese valor en ambos casos.
    """

    def __init__(self, mappings: dict | None = None, derived: dict | None = None, unknown="keep"):
        self.mappings = mappings
        self.derived = derived
        self.unknown = unknown

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = _as_frame(X).copy()
        for column, mapping in (self.mappings or {}).items():
            mapped = X[column].map(mapping)
            fallback = X[column] if self.unknown == "keep" else self.unknown
            result = mapped.where(mapped.notna(), fallback)
            X[column] = result.astype(X[column].dtype) if result.notna().all() else result
        for column, (source, mapping) in (self.derived or {}).items():
            mapped = X[source].map(mapping)
            X[column] = mapped if self.unknown == "keep" else mapped.where(mapped.notna(), self.unknown)
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        new = [c for c in (self.derived or {}) if c not in set(self.feature_names_in_)]
        return np.asarray(list(self.feature_names_in_) + new, dtype=object)


class CategoricalImputer(BaseEstimator, TransformerMixin):
    """Convierte las columnas en etiquetas de texto y sustituye los faltantes por una categoría fija.

    Los identificadores numéricos (``shop_id``, ``item_category_id``) se convierten a texto sin decimales
    (``57`` y no ``57.0``), de modo que los codificadores los traten como categorías.

    Parámetros:

    fill_value : str, por defecto "Desconocido"
        Categoría asignada a los valores faltantes.
    """

    def __init__(self, fill_value: str = "Desconocido"):
        self.fill_value = fill_value

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    @staticmethod
    def _as_labels(series: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series):
            values = series.astype("Float64")
            if (values.dropna() % 1 == 0).all():
                values = values.astype("Int64")
            return values.astype("string")
        return series.astype("string")

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = _as_frame(X)
        return pd.DataFrame({c: self._as_labels(X[c]).fillna(self.fill_value).astype(object) for c in X.columns},
                            index=X.index)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta cada columna entre dos percentiles aprendidos en ``fit``.

    Parámetros:

    lower, upper : float, por defecto 0.01 y 0.99
        Cuantiles inferior y superior. Los límites se calculan solo con los datos de ``fit`` (meses de
        entrenamiento) y se aplican tal cual en ``transform``.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.lower_bounds_ = X.quantile(self.lower)
        self.upper_bounds_ = X.quantile(self.upper)
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_bounds_")
        X = _as_frame(X)
        return X.clip(self.lower_bounds_, self.upper_bounds_, axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


class MeanTargetEncoder(BaseEstimator, TransformerMixin):
    """Sustituye cada categoría por la media del objetivo observada en ``fit``.

    Se ajusta con los meses de entrenamiento, así que no usa información de validación ni de test. Las
    categorías no vistas en ``fit`` reciben la media global del objetivo. Cada columna ``c`` se devuelve
    como ``c_te``.
    """

    def fit(self, X, y):
        X = _as_frame(X)
        if y is None:
            raise ValueError("MeanTargetEncoder necesita el objetivo y en fit")
        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.global_mean_ = float(target.mean())
        self.encodings_ = {c: target.groupby(X[c], observed=True).mean().to_dict() for c in X.columns}
        return self

    def transform(self, X):
        check_is_fitted(self, "encodings_")
        X = _as_frame(X)
        return pd.DataFrame(
            {f"{c}_te": X[c].map(self.encodings_[c]).astype(float).fillna(self.global_mean_) for c in X.columns},
            index=X.index,
        )

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray([f"{c}_te" for c in self.feature_names_in_], dtype=object)


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Envuelve un regresor y recorta sus predicciones a un rango (por defecto [0, 20]).

    El objetivo de la competencia (item_cnt_month) se evalúa recortado a [0, 20], así que el pipeline
    completo devuelve directamente predicciones válidas. El regresor original queda en ``estimator_``.

    Parámetros:

    estimator : regresor de scikit-learn (o compatible, como LightGBM o XGBoost)
        Modelo que se ajusta y cuyas predicciones se recortan.
    lower, upper : float, por defecto 0 y 20
        Límites del recorte.
    """

    def __init__(self, estimator=None, lower: float = 0.0, upper: float = 20.0):
        self.estimator = estimator
        self.lower = lower
        self.upper = upper

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        if hasattr(self.estimator_, "n_features_in_"):
            self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return np.clip(self.estimator_.predict(X), self.lower, self.upper)
