# API de predicción de ventas mensuales — Predict Future Sales

API construida con FastAPI que expone el pipeline completo del proyecto
[Predict Future Sales](https://github.com/LuisCruz1996/predict_future_sales)
(preprocesamiento + LightGBM, `models/full_pipeline.pkl`). Predice
`item_cnt_month`, las unidades que vende un producto en una tienda en un mes,
recortadas a [0, 20] igual que en el entrenamiento.

- El pipeline se carga **una sola vez** al iniciar el API.
- La documentación interactiva (Swagger) está en `/docs`.
- La web app ([predict_future_sales_webapp](https://github.com/LuisCruz1996/predict_future_sales_webapp))
  consume este API; el API no valida la coherencia entre columnas, eso le
  corresponde a la web app.

## Requisitos

- Python 3.11.
- Las dependencias de `requirements.txt`, con versiones fijas. scikit-learn,
  lightgbm, pandas, numpy, scipy, joblib y pyarrow tienen las mismas
  versiones del entorno de entrenamiento (`env_future_sales`); con otras
  versiones el `.pkl` puede no cargar o predecir distinto.

## Instalación

Con conda:

```bash
cd predict_future_sales_api
conda create -n env_future_sales_api -c conda-forge python=3.11 pip
conda activate env_future_sales_api
pip install -r requirements.txt
```

Con venv:

```bash
cd predict_future_sales_api
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cómo levantar el API

```bash
uvicorn app.main:app --reload    # http://127.0.0.1:8000
```

- Swagger: <http://127.0.0.1:8000/docs> (los endpoints de predicción traen
  ejemplos reales listos para probar con *Try it out*).
- Estado: <http://127.0.0.1:8000/health>.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Indica si el API está activo y si el modelo se cargó (versión de scikit-learn y fecha de carga). Responde 503 si el modelo no se cargó. |
| `POST` | `/predict_one_row` | Predice las ventas del mes de **un** par tienda-producto. |
| `POST` | `/predict_multiple_rows` | Predice las ventas del mes de **1 a 1,000** pares tienda-producto. |

## Formato de entrada

Cada fila es un objeto JSON plano con las 21 columnas que espera el pipeline
(las que produce `build_feature_frame` en el repositorio de investigación).

- **Todas las columnas son obligatorias.** Las que admiten null pueden
  enviarse con `null` y el pipeline las imputa; si una columna falta, la
  respuesta es 422.
- **Las columnas adicionales se ignoran** (por ejemplo, `item_id`).
- **Tipos estrictos.** Un texto en una columna numérica responde 422,
  aunque parezca un número (`"abc"` o `"3"`). También responden 422 un
  booleano, un decimal en una columna entera (`11.0` en `month`) y `NaN` o
  infinito. Las columnas decimales sí aceptan enteros (`3` se toma como
  `3.0`). Se decidió así para que un error del cliente no se convierta en
  silencio en una predicción con datos distintos de los que se querían
  enviar.
- Los valores fuera de lo visto en entrenamiento (IDs nuevos, rangos) **no
  se rechazan**: se predicen igual y se registran como advertencia en el
  log.

La tabla se generó a partir de `data/input_schema.json`. Los valores
válidos son los observados en los meses de entrenamiento (12–33):

| # | Columna | Descripción | Tipo | Admite null | Valores válidos (entrenamiento) |
|---|---|---|---|---|---|
| 1 | `pair_lag_1` | Unidades vendidas del par tienda-producto hace 1 mes(es), recortadas a [0, 20]; null si la tienda o el producto no tuvieron ventas ese mes. | decimal | Sí | [0, 20] |
| 2 | `pair_lag_2` | Unidades vendidas del par tienda-producto hace 2 mes(es), recortadas a [0, 20]; null si la tienda o el producto no tuvieron ventas ese mes. | decimal | Sí | [0, 20] |
| 3 | `pair_lag_3` | Unidades vendidas del par tienda-producto hace 3 mes(es), recortadas a [0, 20]; null si la tienda o el producto no tuvieron ventas ese mes. | decimal | Sí | [0, 20] |
| 4 | `pair_lag_6` | Unidades vendidas del par tienda-producto hace 6 mes(es), recortadas a [0, 20]; null si la tienda o el producto no tuvieron ventas ese mes. | decimal | Sí | [0, 20] |
| 5 | `pair_lag_12` | Unidades vendidas del par tienda-producto hace 12 mes(es), recortadas a [0, 20]; null si la tienda o el producto no tuvieron ventas ese mes. | decimal | Sí | [0, 20] |
| 6 | `item_lag_1` | Media de unidades por tienda del producto hace 1 mes(es); null si el producto no tuvo ventas ese mes. | decimal | Sí | [0, 19.4091] |
| 7 | `item_lag_2` | Media de unidades por tienda del producto hace 2 mes(es); null si el producto no tuvo ventas ese mes. | decimal | Sí | [0, 19.4091] |
| 8 | `item_lag_3` | Media de unidades por tienda del producto hace 3 mes(es); null si el producto no tuvo ventas ese mes. | decimal | Sí | [0, 19.4091] |
| 9 | `shop_lag_1` | Media de unidades por producto de la tienda hace 1 mes(es); null si la tienda no tuvo ventas ese mes. | decimal | Sí | [0.000303, 1.79924] |
| 10 | `shop_lag_12` | Media de unidades por producto de la tienda hace 12 mes(es); null si la tienda no tuvo ventas ese mes. | decimal | Sí | [0.000303, 1.52726] |
| 11 | `cat_lag_1` | Media de unidades por par tienda-producto de la categoría principal hace 1 mes(es). | decimal | No | [0.097313, 3.11893] |
| 12 | `cat_lag_12` | Media de unidades por par tienda-producto de la categoría principal hace 12 mes(es). | decimal | No | [0.100025, 3.11893] |
| 13 | `shopcat_lag_1` | Media de unidades por producto de la tienda en la categoría principal hace 1 mes(es); null si no hubo ventas de esa combinación ese mes. | decimal | Sí | [0, 11.5385] |
| 14 | `shopcat_lag_12` | Media de unidades por producto de la tienda en la categoría principal hace 12 mes(es); null si no hubo ventas de esa combinación ese mes. | decimal | Sí | [0, 11.2308] |
| 15 | `item_price_mean` | Precio medio histórico del producto (ingresos / unidades) en los meses anteriores; null si no tiene ventas previas. | decimal | Sí | [4.125, 34,823.3] |
| 16 | `months_since_last_sale` | Meses desde la última venta del par tienda-producto; null si el par nunca vendió. | decimal | Sí | [1, 33] |
| 17 | `item_age` | Meses desde la primera venta del producto; 0 si es nuevo. | entero | No | [0, 33] |
| 18 | `shop_age` | Meses desde la primera venta de la tienda; 0 si es nueva. | entero | No | [0, 33] |
| 19 | `month` | Mes del año (1-12) del mes que se predice; 11 para noviembre de 2015 (mes 34). | entero | No | 1–12 |
| 20 | `shop_id` | ID de la tienda, después de unificar las duplicadas (0→57, 1→58, 11→10). | entero | No | 2–7, 10, 12–19, 21–22, 24–31, 33–59 |
| 21 | `item_category_id` | ID de la subcategoría del producto. | entero | No | 2–9, 11–47, 49–51, 53–83 |

Ejemplo de una fila (`data/example_one_row.json`, un par real del mes 34):

```json
{
  "pair_lag_1": 6.0, "pair_lag_2": 2.0, "pair_lag_3": 5.0,
  "pair_lag_6": 1.0, "pair_lag_12": 2.0,
  "item_lag_1": 0.136364, "item_lag_2": 0.046512, "item_lag_3": 0.119048,
  "shop_lag_1": 0.29928, "shop_lag_12": 0.362543,
  "cat_lag_1": 0.415563, "cat_lag_12": 0.608054,
  "shopcat_lag_1": 0.9035, "shopcat_lag_12": 1.124251,
  "item_price_mean": 209.256409, "months_since_last_sale": 1.0,
  "item_age": 30, "shop_age": 30, "month": 11,
  "shop_id": 55, "item_category_id": 31
}
```

## Ejemplos con curl

Desde la carpeta del repositorio, con el API corriendo. En bash, Git Bash,
macOS o Linux:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d @data/example_one_row.json

curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d @data/example_multiple_rows.json
```

En PowerShell hay que usar `curl.exe`, porque `curl` es un alias de
`Invoke-WebRequest`. Además, el `@` va entre comillas:

```powershell
curl.exe http://127.0.0.1:8000/health

curl.exe -X POST http://127.0.0.1:8000/predict_one_row `
  -H "Content-Type: application/json" `
  --data-binary "@data/example_one_row.json"

curl.exe -X POST http://127.0.0.1:8000/predict_multiple_rows `
  -H "Content-Type: application/json" `
  --data-binary "@data/example_multiple_rows.json"
```

## Respuestas

`GET /health` (200):

```json
{
  "estado": "ok",
  "modelo_cargado": true,
  "version_scikit_learn": "1.9.1",
  "fecha_carga": "2026-12-17 15:47:28"
}
```

`POST /predict_one_row` (200). `item_cnt_month` va redondeado a 2
decimales y `timestamp` usa el formato `YYYY-MM-DD HH:MM:SS`:

```json
{
  "uuid": "86af446e-6209-4f4b-8a5a-c0f270d57751",
  "item_cnt_month": 4.04,
  "timestamp": "2026-12-17 15:47:28"
}
```

`POST /predict_multiple_rows` (200). Recibe un arreglo JSON sin llave
contenedora y devuelve un resultado por fila, en el mismo orden. Cada fila
se valida por separado: una fila inválida devuelve `item_cnt_month: null` y
el motivo en `error`, y las demás se predicen igual, en un solo llamado al
modelo. El `timestamp` es el mismo para todo el lote y cada fila tiene su
propio `uuid`:

```json
[
  {"indice": 0, "uuid": "a210d7f4-b706-41c4-afef-a144d88cdb45",
   "item_cnt_month": 4.04, "timestamp": "2026-12-17 15:47:29",
   "error": null},
  {"indice": 1, "uuid": "e56218cc-2830-477c-97fc-e4be2fc8053e",
   "item_cnt_month": null, "timestamp": "2026-12-17 15:47:29",
   "error": "pair_lag_1: debe ser un número (se recibió str: 'abc')"},
  {"indice": 2, "uuid": "e2e1cbea-a2ea-4ccb-aa7b-9c7d29736491",
   "item_cnt_month": 0.03, "timestamp": "2026-12-17 15:47:29",
   "error": null}
]
```

## Errores

| Código | Cuándo |
|---|---|
| 422 | Falta una columna obligatoria, una columna numérica trae texto, booleano o `NaN`, o una columna que no admite null llega en null. En `/predict_multiple_rows`, todo el lote responde 422 si el cuerpo no es un arreglo, está vacío o tiene más de 1,000 filas. |
| 500 | El modelo devolvió un valor no numérico o infinito. |
| 503 | El modelo no se pudo cargar al iniciar el API. |

Un 422 trae el `uuid` de la solicitud y, en `detail`, la columna y el
motivo de cada error:

```json
{
  "uuid": "7f758e08-02ea-45fa-8748-1f6e328aead1",
  "detail": [
    {"columna": "pair_lag_1",
     "motivo": "debe ser un número (se recibió str: 'abc')",
     "tipo": "float_type"},
    {"columna": "month",
     "motivo": "falta la columna obligatoria (puede enviarse con null)",
     "tipo": "missing"}
  ]
}
```

Un 500 trae el motivo en `detail`:

```json
{"detail": "El modelo devolvió un valor no numérico o infinito para la(s) fila(s) [0]"}
```

## Registro (logs)

Cada solicitud queda en `logs/api.log`. El archivo rota al llegar a 5 MB y
se conservan 5 respaldos (`api.log.1` … `api.log.5`). La carpeta `logs/` no
se sube al repositorio.

- **Una línea por solicitud**, con su uuid, el endpoint, el número de filas,
  el estado HTTP y el tiempo de respuesta en milisegundos.
- **Advertencias** (`WARNING`), que no rechazan la solicitud:
  - tiendas o subcategorías no vistas en entrenamiento (según
    `data/training_categories.json`), y tiendas duplicadas o excluidas del
    entrenamiento;
  - valores fuera del rango de entrenamiento (según
    `data/input_schema.json`);
  - columnas que llegaron en null y que el pipeline imputará;
  - predicciones fuera del rango esperado: saturadas en el límite de 20 o
    por encima del percentil 99 de las predicciones del mes 34 (4.18).
- **Rechazos y fallas**: los 422 con la causa y los 500 con su uuid.

En `/predict_multiple_rows`, cada advertencia lleva el uuid de la fila, el
del lote (`lote=`) y su índice (`fila=`).

```text
2026-12-17 15:47:28,281 | INFO | Modelo cargado: full_pipeline.pkl (scikit-learn 1.9.1)
2026-12-17 15:47:29,119 | INFO | uuid=86af446e-... endpoint=POST /predict_one_row filas=1 estado=200 tiempo_ms=122.7
2026-12-17 15:47:29,263 | WARNING | uuid=e2e1cbea-... lote=a286dad4-... fila=2 advertencia: columnas en null que el pipeline imputará: pair_lag_2, pair_lag_3, pair_lag_6, pair_lag_12, item_lag_2, item_lag_3, months_since_last_sale
2026-12-17 15:47:29,310 | INFO | uuid=a286dad4-... endpoint=POST /predict_multiple_rows filas=3 estado=200 tiempo_ms=50.6
2026-12-17 15:47:38,299 | INFO | uuid=7f758e08-... endpoint=POST /predict_one_row filas=- estado=422 tiempo_ms=1.4
```

## Origen del modelo

`models/full_pipeline.pkl` (6.6 MB) está incluido en este repositorio. Es
una copia del archivo `models/full_pipeline.pkl` del repositorio de
investigación ([predict_future_sales](https://github.com/LuisCruz1996/predict_future_sales),
commit `00e6255`, notebook `04_model_training_n_tunning.ipynb`). Se
entrenó con los meses 12–33 (enero de 2014 a octubre de 2015).

Para regenerarlo, ejecutar el notebook 04 de ese repositorio y copiar el
archivo a `models/`. Los archivos de `data/` (esquema de entrada,
categorías de entrenamiento y ejemplos) se generan allí con
`python -m predict_future_sales.export`, en `exports/api/`.

El pipeline usa transformadores propios. `predict_future_sales/transformers.py`
es una copia sin cambios de ese repositorio y conserva la misma ruta de
módulo para que joblib encuentre las clases al cargar el `.pkl`.

## Pruebas

```bash
pytest           # 24 pruebas de los endpoints, el esquema y el log
ruff check .     # estilo PEP 8, líneas de 79 caracteres
```

Las pruebas usan `TestClient` y comprueban, entre otras cosas, que las
predicciones del API para los ejemplos coinciden con las de
`full_pipeline.pkl` cargado directamente con joblib.

## Estructura

```text
app/
  main.py        # FastAPI: lifespan (carga del modelo), endpoints y logs
  config.py      # Rutas y constantes
  schemas.py     # Modelos Pydantic de entrada y salida
  model.py       # Carga del pipeline y predicción
  logger.py      # Configuración de logs/api.log con rotación
  warnings.py    # Detección de advertencias
data/            # Esquema, categorías de entrenamiento y ejemplos
models/          # full_pipeline.pkl
predict_future_sales/
  transformers.py  # Transformadores propios del pipeline
tests/           # Pruebas con pytest
```

## Evidencia

La evidencia completa del Proyecto 3 (dashboard, predicción de uno y varios
pares y manejo del API apagado) está en la sección
[Evidencia de funcionamiento](https://github.com/LuisCruz1996/predict_future_sales_webapp#evidencia-de-funcionamiento) de la web app.

![Swagger: respuesta 200 de /predict_one_row](docs/05_swagger.png)

Desde la documentación interactiva (`/docs`), `/predict_one_row` responde
200 con el UUID, la predicción y la fecha.

## Licencia

MIT. Ver [LICENSE](LICENSE).
