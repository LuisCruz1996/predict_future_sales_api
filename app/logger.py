"""Configuración del registro en ``logs/api.log``."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config import LOG_BACKUP_COUNT, LOG_FILE, LOG_FORMAT, LOG_MAX_BYTES

LOGGER_NAME = "predict_future_sales_api"


def setup_logger(log_file: Path = LOG_FILE) -> logging.Logger:
    """Configura el logger del API con rotación por tamaño.

    El archivo rota al llegar a ``LOG_MAX_BYTES`` y se conservan
    ``LOG_BACKUP_COUNT`` respaldos (``api.log.1``, ``api.log.2``...).
    Llamarla varias veces no duplica los manejadores.

    Args:
        log_file: Ruta del archivo de registro.

    Returns:
        Logger configurado.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_file, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8")
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
