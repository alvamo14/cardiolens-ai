# Guía de ingeniería

Reglas del proyecto. Cualquier cambio debe respetarlas.

## Estándar de código
- Python 3.11+ con *type hints* estrictos, modular y sin notebooks en `src/`.
- Formato y lint con `ruff` (`make lint`). Sin `TODO`s ni código muerto.

## Reglas de ingeniería ML
1. **Cero data leakage.** Split oficial por paciente de PTB-XL (`strat_fold`): 1–8 train, 9 validación, 10 test.
   Todo escalado o estadística se ajusta solo con train; los umbrales de decisión, solo con validación.
   El fold 10 se usa únicamente en la evaluación final.
2. **Guiado por configuración.** Hiperparámetros, rutas y semillas viven en `configs/config.yaml`; nunca en el código.
3. **Reproducibilidad.** Cada entrypoint fija las semillas (`random`, `numpy`, `torch`) con `set_seed`.
4. **Tests.** Todo módulo crítico de datos y modelo tiene tests en `tests/` que comprueban shapes, rangos de salida y ausencia de NaNs.

## Comandos
| Acción | Comando |
|---|---|
| Instalar dependencias | `make setup` |
| Descargar PTB-XL (idempotente) | `make data` |
| Entrenar | `make train` |
| Evaluar en fold 10 | `make eval` |
| Tests | `make test` |
| Lint | `make lint` |
| App | `make app` |

Sin `make` (p. ej. Windows): `uv run python -m src.data.download`, `uv run python -m src.train`,
`uv run python -m src.evaluate`, `uv run pytest`, `uv run streamlit run app/streamlit_app.py`.
Todos los entrypoints aceptan `--config ruta.yaml`. Para 500 Hz basta con `data.sampling_rate: 500`.

## Flujo de trabajo
- Antes de dar un cambio por bueno: `make lint` y `make test` en verde.
- Las métricas publicadas deben salir de `make eval` sobre el fold 10.
- No se versionan `data/` ni los pesos del modelo; sí `reports/metrics.json` y las figuras del README.
