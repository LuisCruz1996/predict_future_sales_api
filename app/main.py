"""API de predicción de ventas mensuales (FastAPI).

Levantar con::

    uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
import time
from typing import Annotated, Any
import uuid

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
import sklearn

from app.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    DECIMALS,
    MAX_ROWS,
    MIN_ROWS,
    MODEL_PATH,
    TIMESTAMP_FORMAT,
)
from app.logger import setup_logger
from app.model import PredictionError, PredictionModel, load_model
from app.schemas import (
    EXAMPLE_MULTIPLE_ROWS,
    HealthResponse,
    PredictionInput,
    PredictionResponse,
    RowPrediction,
    describe_errors,
    error_location,
    error_message,
)
from app.warnings import (
    TrainingReference,
    input_warnings,
    load_reference,
    prediction_warnings,
)

logger = setup_logger()

# Rutas de documentación que no se registran en el log
UNLOGGED_PREFIXES = ("/docs", "/redoc", "/openapi.json", "/favicon.ico")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline una sola vez al iniciar el API.

    Si la carga falla, el API arranca igual: ``/health`` lo informa y los
    endpoints de predicción responden 503.

    Args:
        app: Aplicación FastAPI.
    """
    app.state.model = None
    app.state.model_error = None
    app.state.reference = load_reference()
    try:
        app.state.model = load_model(MODEL_PATH)
        logger.info(f"Modelo cargado: {MODEL_PATH.name} "
                    f"(scikit-learn {sklearn.__version__})")
    except Exception as exc:  # noqa: BLE001 - se informa en /health
        app.state.model_error = f"{type(exc).__name__}: {exc}"
        logger.error(f"No se pudo cargar el modelo: "
                     f"{app.state.model_error}")
    yield
    logger.info("API detenido")


app = FastAPI(title=API_TITLE, version=API_VERSION,
              description=API_DESCRIPTION, lifespan=lifespan)


@app.middleware("http")
async def log_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Asigna un uuid a cada solicitud y registra una línea al terminar.

    La línea incluye uuid, endpoint, número de filas, estado HTTP y
    tiempo de respuesta en milisegundos.

    Args:
        request: Solicitud entrante.
        call_next: Siguiente manejador.

    Returns:
        Respuesta del endpoint.
    """
    start = time.perf_counter()
    request.state.uuid = str(uuid.uuid4())
    request.state.timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    request.state.rows = "-"
    response = await call_next(request)
    if not request.url.path.startswith(UNLOGGED_PREFIXES):
        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"uuid={request.state.uuid} "
                    f"endpoint={request.method} {request.url.path} "
                    f"filas={request.state.rows} "
                    f"estado={response.status_code} "
                    f"tiempo_ms={elapsed:.1f}")
    return response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
        request: Request, exc: RequestValidationError) -> JSONResponse:
    """Responde 422 con la causa de cada error en español.

    Args:
        request: Solicitud rechazada.
        exc: Errores de validación de FastAPI.

    Returns:
        Respuesta 422 con ``detail``.
    """
    detail = [{"columna": error_location(e), "motivo": error_message(e),
               "tipo": e.get("type")} for e in exc.errors()]
    summary = "; ".join(f"{d['columna']}: {d['motivo']}" for d in detail)
    logger.warning(f"uuid={request.state.uuid} solicitud rechazada (422): "
                   f"{summary}")
    return JSONResponse(status_code=422, content={
        "uuid": request.state.uuid, "detail": detail})


def get_model(request: Request) -> PredictionModel:
    """Devuelve el modelo cargado o responde 503.

    Args:
        request: Solicitud actual.

    Returns:
        Modelo cargado en el arranque.

    Raises:
        HTTPException: 503 si el modelo no se cargó.
    """
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail=(
            "El modelo no está cargado: "
            f"{request.app.state.model_error}"))
    return model


def predict_or_500(request: Request,
                   rows: list[PredictionInput]) -> list[float]:
    """Predice y convierte un valor no numérico o infinito en un 500.

    Args:
        request: Solicitud actual.
        rows: Filas validadas.

    Returns:
        Predicciones sin redondear, en el orden de ``rows``.

    Raises:
        HTTPException: 503 sin modelo; 500 si devolvió NaN o infinito.
    """
    model = get_model(request)
    try:
        return [float(value) for value in model.predict(rows)]
    except PredictionError as exc:
        logger.error(f"uuid={request.state.uuid} {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def log_warnings(messages: list[str], prefix: str) -> None:
    """Registra cada advertencia con el identificador de la fila.

    Args:
        messages: Advertencias.
        prefix: Identificación de la solicitud o fila en el log.
    """
    for message in messages:
        logger.warning(f"{prefix} advertencia: {message}")


@app.get("/health", response_model=HealthResponse, tags=["Estado"])
def health(request: Request) -> JSONResponse:
    """Indica si el API está activo y si el modelo se cargó."""
    model: PredictionModel | None = request.app.state.model
    content = HealthResponse(
        estado="ok" if model else "error",
        modelo_cargado=model is not None,
        version_scikit_learn=sklearn.__version__,
        fecha_carga=model.loaded_at_text if model else None,
    )
    return JSONResponse(status_code=200 if model else 503,
                        content=content.model_dump())


@app.post("/predict_one_row", response_model=PredictionResponse,
          tags=["Predicción"])
def predict_one_row(row: PredictionInput,
                    request: Request) -> PredictionResponse:
    """Predice las ventas del mes de un par tienda-producto."""
    request.state.rows = 1
    reference: TrainingReference = request.app.state.reference
    prefix = f"uuid={request.state.uuid}"
    log_warnings(input_warnings(row, reference), prefix)
    (prediction,) = predict_or_500(request, [row])
    log_warnings(prediction_warnings(prediction, reference), prefix)
    return PredictionResponse(uuid=request.state.uuid,
                              item_cnt_month=round(prediction, DECIMALS),
                              timestamp=request.state.timestamp)


RowsBody = Annotated[
    list[Any],
    Body(min_length=MIN_ROWS, max_length=MAX_ROWS,
         description=("Arreglo JSON (sin llave contenedora) de 1 a 1,000 "
                      "filas con las mismas columnas de /predict_one_row."),
         openapi_examples={"tres_pares": {
             "summary": "Tres pares reales del mes 34 (uno con null)",
             "value": EXAMPLE_MULTIPLE_ROWS}}),
]


@app.post("/predict_multiple_rows", response_model=list[RowPrediction],
          tags=["Predicción"])
def predict_multiple_rows(rows: RowsBody,
                          request: Request) -> list[RowPrediction]:
    """Predice las ventas del mes de 1 a 1,000 pares tienda-producto.

    Cada fila se valida por separado: una fila inválida devuelve
    ``item_cnt_month: null`` y su error, y las demás se predicen en un
    solo llamado al modelo. El timestamp es el mismo para todo el lote.
    """
    request.state.rows = len(rows)
    reference: TrainingReference = request.app.state.reference
    timestamp = request.state.timestamp
    results = [RowPrediction(indice=i, uuid=str(uuid.uuid4()),
                             item_cnt_month=None, timestamp=timestamp,
                             error=None) for i in range(len(rows))]

    def prefix(index: int) -> str:
        return (f"uuid={results[index].uuid} lote={request.state.uuid} "
                f"fila={index}")

    valid: list[tuple[int, PredictionInput]] = []
    for index, raw in enumerate(rows):
        try:
            row = PredictionInput.model_validate(raw)
        except ValidationError as exc:
            results[index].error = describe_errors(exc.errors())
            logger.warning(f"{prefix(index)} fila inválida: "
                           f"{results[index].error}")
            continue
        valid.append((index, row))
        log_warnings(input_warnings(row, reference), prefix(index))

    if valid:
        predictions = predict_or_500(request, [row for _, row in valid])
        for (index, _), prediction in zip(valid, predictions, strict=True):
            results[index].item_cnt_month = round(prediction, DECIMALS)
            log_warnings(prediction_warnings(prediction, reference),
                         prefix(index))
    return results
