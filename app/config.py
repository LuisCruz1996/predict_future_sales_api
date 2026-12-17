"""Rutas y constantes del API."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# Modelo y archivos exportados por el repositorio de investigación
MODEL_PATH = BASE_DIR / "models" / "full_pipeline.pkl"
DATA_DIR = BASE_DIR / "data"
INPUT_SCHEMA_PATH = DATA_DIR / "input_schema.json"
TRAINING_CATEGORIES_PATH = DATA_DIR / "training_categories.json"
EXAMPLE_ONE_ROW_PATH = DATA_DIR / "example_one_row.json"
EXAMPLE_MULTIPLE_ROWS_PATH = DATA_DIR / "example_multiple_rows.json"

# Registro
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "api.log"
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"

# Solicitudes y respuestas
MIN_ROWS = 1
MAX_ROWS = 1_000
DECIMALS = 2
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# Advertencias de predicción: percentil de las predicciones del mes 34
# guardado en training_categories.json
PREDICTION_PERCENTILE_KEY = "p99"

API_TITLE = "API de predicción de ventas mensuales"
API_VERSION = "1.0.0"
API_DESCRIPTION = (
    "Predice `item_cnt_month` (unidades vendidas en el mes) de pares "
    "tienda-producto con el pipeline completo del proyecto Predict Future "
    "Sales (`full_pipeline.pkl`, LightGBM). El pipeline se carga una sola "
    "vez al iniciar el API."
)
