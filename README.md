# 🫀 CardioLens-AI

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Dataset](https://img.shields.io/badge/dataset-PTB--XL-informational)
![Macro-AUC](https://img.shields.io/badge/Macro--AUC%20(fold%2010)-0.929-brightgreen)
![Lint](https://img.shields.io/badge/lint-ruff-261230)
[![CI](https://github.com/alvamo14/cardiolens-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/alvamo14/cardiolens-ai/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-green)
[![Demo](https://img.shields.io/badge/demo-en%20vivo-ff4b4b?logo=streamlit&logoColor=white)](https://cardiolens-ai-ylwgqmhvd4ovbgznqbx83q.streamlit.app/)

Detección **multietiqueta** de patologías cardíacas en electrocardiogramas de **12 derivaciones**, con una 1D-ResNet entrenada sobre PTB-XL (21.388 ECGs clínicos etiquetados) y un dashboard clínico en Streamlit con **explicabilidad Grad-CAM**.

**[Probar la demo en vivo →](https://cardiolens-ai-ylwgqmhvd4ovbgznqbx83q.streamlit.app/)** (la primera carga puede tardar unos segundos si la app estaba dormida).

> ⚠️ Proyecto de investigación/portfolio. No es un dispositivo médico ni debe usarse para diagnóstico.

![CardioLens](docs/app_light.png)
*Dashboard sobre un ECG real del fold 10: el modelo detecta un infarto de miocardio (coincide con el diagnóstico de los médicos) y el mapa Grad-CAM marca en rojo los momentos en que se fijó.*

<details>
<summary>Modo oscuro</summary>

![CardioLens modo oscuro](docs/app_dark.png)

</details>

## Problema clínico

El ECG es la prueba cardiológica más extendida, pero su interpretación experta es escasa y variable. Un mismo registro puede mostrar varias patologías a la vez, por lo que se plantea como clasificación **multietiqueta** sobre las 5 superclases diagnósticas de PTB-XL:

| Clase | Significado |
|---|---|
| NORM | ECG normal |
| MI | Infarto de miocardio |
| STTC | Cambios ST/T |
| CD | Trastornos de conducción |
| HYP | Hipertrofia |

## Arquitectura

```mermaid
flowchart LR
    A[PTB-XL<br/>12 leads · 100 Hz · 10 s] --> B[Filtro Butterworth<br/>0.5–40 Hz, fase cero]
    B --> C[z-score por derivación<br/>ajustado SOLO en train]
    C --> D[Stem Conv1D<br/>k=15, stride 2]
    D --> E[4 stages ResNet 1D<br/>32→64→128→256 · 2 bloques]
    E --> F[Global Avg Pool]
    F --> G[Linear → 5 logits<br/>sigmoid]
    E -.activaciones + gradientes.-> H[Grad-CAM 1D]
    G --> I[Probabilidades + umbrales F1<br/>calibrados en val]
    H --> J[Streamlit: 12 leads 6×2<br/>+ mapa de calor]
    I --> J
```

~2,19 M de parámetros, `BCEWithLogitsLoss` con `pos_weight`, AdamW + CosineAnnealing, early stopping por Macro-AUC de validación.

## Metodología (sin data leakage)

- **Split oficial por paciente** de PTB-XL con `strat_fold`: folds 1–8 train (17.084), 9 validación (2.146), 10 test (2.158). El código verifica que los splits sean disjuntos.
- La normalización por derivación se ajusta **solo con train** y se guarda en `models/scaler.npz`.
- Los **umbrales de decisión** (F1 óptimo por clase) se eligen en **validación** y se aplican al test sin reajustar.
- El modelo se selecciona por AUC en el fold 9; el **fold 10 solo se usa en `make eval`**.
- Todo parámetro, ruta y semilla vive en [`configs/config.yaml`](configs/config.yaml).
- Etiquetas: códigos SCP diagnósticos agregados a superclase (`scp_statements.csv`); se descartan los ECGs sin ninguna superclase.

## Resultados (fold 10, n = 2.158, 100 Hz)

**Macro-AUC = 0,9285** (IC 95 % bootstrap: 0,9203 – 0,9347) · Macro-F1 = 0,752 · Macro-ECE = 0,054

| Clase | Prevalencia | AUC | F1 | Precisión | Recall | Umbral (val) | ECE |
|---|---|---|---|---|---|---|---|
| NORM | 44,6 % | 0,950 | 0,867 | 0,826 | 0,912 | 0,66 | 0,077 |
| MI | 25,5 % | 0,932 | 0,748 | 0,757 | 0,738 | 0,56 | 0,048 |
| STTC | 24,1 % | 0,939 | 0,780 | 0,769 | 0,791 | 0,55 | 0,048 |
| CD | 23,0 % | 0,926 | 0,764 | 0,782 | 0,746 | 0,44 | 0,038 |
| HYP | 12,1 % | 0,895 | 0,602 | 0,549 | 0,668 | 0,46 | 0,060 |

Mejor época: 24 (val Macro-AUC 0,931). Entrenado en CPU en ~2 h. Métricas completas en [`reports/metrics.json`](reports/metrics.json).

| Curvas ROC | Calibración |
|---|---|
| ![ROC](reports/roc.png) | ![Calibración](reports/calibration.png) |

**Limitaciones.** Un solo entrenamiento (una semilla); HYP es la clase más difícil (menor prevalencia). El Grad-CAM es *temporal*: como las 12 derivaciones se mezclan en la primera convolución, indica **cuándo** pesa la señal, no en qué derivación.

## Prueba rápida (sin descargar nada)

El repo incluye los pesos entrenados (`models/`) y 43 ECGs reales del fold 10 (`examples/`: 35 aciertos repartidos por patología y 8 fallos del modelo, a propósito):

```bash
git clone https://github.com/alvamo14/cardiolens-ai.git && cd cardiolens-ai
uv sync
uv run streamlit run app/streamlit_app.py
```

## Reproducir el entrenamiento

```bash
make setup     # uv sync (PyTorch solo-CPU)
make data      # descarga idempotente de PTB-XL (~1,8 GB)
make train     # entrena -> models/best.pt, models/scaler.npz
make eval      # evalúa en fold 10 -> reports/metrics.json, models/thresholds.json
make test      # pytest
make lint      # ruff
make app       # dashboard Streamlit
```

Sin `make` (Windows): `uv run python -m src.data.download`, `uv run python -m src.train`, `uv run python -m src.evaluate`, `uv run pytest`, `uv run streamlit run app/streamlit_app.py`.

Para 500 Hz, cambia `data.sampling_rate` a `500` en la config y repite `data`/`train`/`eval`.

### Dashboard

- Pensado también para no clínicos: lectura en lenguaje llano, ayuda integrada («¿Cómo se lee?») y todo en una sola pantalla.
- Pacientes reales del fold 10 (con el diagnóstico de los médicos para comparar) o subida de `.npy` / `.csv` (T×12 o 12×T).
- Las 12 derivaciones en grid clínico 6×2 (I–aVF | V1–V6) con Plotly.
- Grad-CAM activable y selector de patología a explicar; barras de probabilidad con el umbral óptimo.
- Modo claro y oscuro.

Nota: el modelo **diagnostica lo que muestra el ECG, no predice riesgo futuro**.

## Estructura

```
configs/config.yaml     hiperparámetros, rutas, semilla
src/data/               descarga, preprocesado, Dataset multietiqueta
src/models/             ResNet1D y Grad-CAM 1D
src/train.py            entrenamiento      src/evaluate.py   evaluación
app/streamlit_app.py    dashboard          tests/            pytest
CONTRIBUTING.md         reglas de ingeniería (leakage, config, tests)
```

## Dataset

Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data 2020 (PhysioNet, CC BY 4.0).

## Licencia

MIT. Ver [LICENSE](LICENSE).
