"""CardioLens-AI: lectura asistida de electrocardiogramas.

Ejecutar con: `make app` (o `uv run streamlit run app/streamlit_app.py`).
"""

from __future__ import annotations

import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from numpy.typing import NDArray
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_labeled_dataframe, load_record  # noqa: E402
from src.data.preprocessing import LeadScaler, filter_record, fix_length  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.models.gradcam1d import GradCAM1D  # noqa: E402
from src.models.resnet1d import ResNet1D  # noqa: E402
from src.utils.config import Config, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
EXAMPLES_DIR = CONFIG_PATH.parents[1] / "examples"

# Orden en PTB-XL; el grid se dibuja en 2 columnas: extremidades | pecho.
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Nombre claro + una frase para quien no es clínico.
CLASS_TEXT: dict[str, tuple[str, str]] = {
    "NORM": ("ECG normal", "Sin alteraciones relevantes."),
    "MI": ("Infarto de miocardio", "Una zona del corazón dañada por falta de riego."),
    "STTC": ("Cambios en la recuperación", "El corazón se recupera de forma anómala tras cada latido."),
    "CD": ("Fallo de conducción", "La señal eléctrica viaja con retraso o por un camino anómalo."),
    "HYP": ("Corazón engrosado", "Las paredes del corazón son más gruesas de lo normal."),
}

THEMES = {
    "light": {
        "bg": "#f5f2ec", "panel": "#fbf9f5", "ink": "#1d2127", "muted": "#6b7078", "line": "#ded9cf",
        "accent": "#b3372c", "accent_rgb": "179,55,44", "track": "#e6e1d6", "ecg": "#1d2127",
        "grid": "#ecd9d2", "plot_bg": "#fbf4ef",
    },
    "dark": {
        "bg": "#121519", "panel": "#1a1e24", "ink": "#e8e6e1", "muted": "#8d939c", "line": "#2b3139",
        "accent": "#ff7a6b", "accent_rgb": "255,122,107", "track": "#2b3139", "ecg": "#e8e6e1",
        "grid": "#262c33", "plot_bg": "#161a1f",
    },
}

st.set_page_config(page_title="CardioLens", layout="wide", initial_sidebar_state="collapsed")


def inline_name(c: str) -> str:
    """Nombre de la clase para usar dentro de una frase (en minúscula salvo la sigla ECG)."""
    name = CLASS_TEXT[c][0]
    return name if name.startswith("ECG") else name.lower()


# ----------------------------------------------------------------------------- estilos
def inject_css(t: dict[str, str]) -> None:
    css = f"""
    <style>
    :root {{ --bg:{t['bg']}; --panel:{t['panel']}; --ink:{t['ink']}; --muted:{t['muted']};
             --line:{t['line']}; --accent:{t['accent']}; --track:{t['track']}; }}
    header[data-testid="stHeader"], footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{display:none !important;}}
    .stApp, [data-testid="stAppViewContainer"] {{background:var(--bg); color:var(--ink);}}
    [data-testid="stMainBlockContainer"] {{padding:1rem 1.6rem 0.4rem 1.6rem; max-width:100%;}}
    [data-testid="stVerticalBlock"] {{gap:0.55rem;}}
    .element-container:has(> style), .element-container:has(> [data-testid="stHtml"] style) {{display:none;}}
    html, body, .stApp, p, label, span, div {{font-family:"Segoe UI","Helvetica Neue",Arial,sans-serif;}}
    .brand {{font-family:Georgia,"Times New Roman",serif; font-size:1.7rem; font-weight:600; color:var(--ink);
             letter-spacing:-0.01em; line-height:1.1;}}
    .brand em {{color:var(--accent); font-style:normal;}}
    .tagline {{color:var(--muted); font-size:0.88rem; margin-top:0.15rem;}}
    .caption {{color:var(--muted); font-size:0.82rem; line-height:1.3;}}
    .caption b {{color:var(--ink); font-weight:600;}}
    .swatch {{display:inline-block; width:0.9em; height:0.9em; border-radius:2px; vertical-align:-0.1em;
              background:rgba({t['accent_rgb']},0.45); margin-right:0.3em;}}
    /* widgets */
    label, [data-testid="stWidgetLabel"] p {{color:var(--muted) !important; font-size:0.78rem !important;}}
    [data-testid="stSelectbox"] [role="group"] {{background:var(--panel) !important; border:1px solid var(--line) !important;
        border-radius:8px;}}
    [data-testid="stSelectbox"] input {{background:transparent !important; color:var(--ink) !important;
        -webkit-text-fill-color:var(--ink) !important;}}
    [data-testid="stSelectbox"] svg {{fill:var(--muted); color:var(--muted);}}
    [role="listbox"], [role="listbox"] [role="option"] {{background:var(--panel) !important; color:var(--ink) !important;}}
    [role="listbox"] [role="option"][data-focused="true"], [role="listbox"] [role="option"]:hover {{background:var(--track) !important;}}
    .stButton > button, [data-testid="stPopover"] > div > button {{background:var(--panel); color:var(--ink);
        border:1px solid var(--line); border-radius:8px; min-height:2.4rem; padding:0 0.9rem;}}
    .stButton > button:hover, [data-testid="stPopover"] > div > button:hover {{border-color:var(--accent); color:var(--accent);}}
    [data-testid="stPopoverBody"], [data-testid="stPopoverBody"] * {{background-color:var(--panel); color:var(--ink);}}
    button[data-variant="segmented_control"] {{background:var(--panel) !important; color:var(--ink) !important;
        border-color:var(--line) !important;}}
    button[data-variant="segmented_control"][data-selected="true"] {{background:var(--accent) !important; color:#fff !important;
        border-color:var(--accent) !important;}}
    button[data-variant="segmented_control"] p {{color:inherit !important;}}
    [data-testid="stFileUploaderDropzone"] {{background:var(--bg); border-color:var(--line);}}
    [data-testid="stFileUploaderDropzone"] * {{color:var(--ink);}}
    [data-testid="stToggle"] p {{color:var(--ink) !important; font-size:0.85rem !important;}}
    /* panel de resultados */
    .panel {{background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:1rem 1.1rem;}}
    .verdict-label {{color:var(--muted); font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em;}}
    .verdict {{font-family:Georgia,serif; font-size:1.35rem; line-height:1.25; margin:0.2rem 0 0.15rem 0; color:var(--ink);}}
    .truth {{font-size:0.82rem; color:var(--muted); padding-bottom:0.7rem; margin-bottom:0.6rem;
             border-bottom:1px solid var(--line);}}
    .truth b {{color:var(--ink);}}
    .row {{margin-bottom:0.7rem;}}
    .row-head {{display:flex; justify-content:space-between; align-items:baseline; font-size:0.9rem;}}
    .row-head .name {{font-weight:600; color:var(--ink);}}
    .row-head .pct {{font-variant-numeric:tabular-nums; color:var(--muted);}}
    .row.on .pct {{color:var(--accent); font-weight:700;}}
    .row-desc {{font-size:0.76rem; color:var(--muted); margin:0.05rem 0 0.28rem 0;}}
    .track {{position:relative; height:8px; background:var(--track); border-radius:4px;}}
    .fill {{height:100%; border-radius:4px; background:var(--muted); opacity:0.55;}}
    .row.on .fill {{background:var(--accent); opacity:1;}}
    .tick {{position:absolute; top:-3px; width:2px; height:14px; background:var(--ink); opacity:0.55; border-radius:1px;}}
    .legend {{font-size:0.72rem; color:var(--muted); margin-top:0.2rem;}}
    .notice {{font-size:0.72rem; color:var(--muted); margin-top:0.5rem; line-height:1.3;}}
    /* el gráfico ocupa el alto restante de la ventana */
    [data-testid="stPlotlyChart"], [data-testid="stPlotlyChart"] > div {{height:calc(100vh - 205px) !important; min-height:430px;}}
    @media (max-height: 800px) {{
        .row-desc, .legend {{display:none;}}
        .row {{margin-bottom:0.55rem;}}
        .panel {{padding:0.8rem 1rem;}}
        .verdict {{font-size:1.15rem;}}
        .truth {{padding-bottom:0.5rem; margin-bottom:0.5rem;}}
    }}
    </style>
    """
    st.html(css)


# ----------------------------------------------------------------------------- datos y modelo
@st.cache_resource(show_spinner="Cargando modelo ...")
def load_artifacts() -> tuple[Config, ResNet1D, LeadScaler, dict[str, float]]:
    cfg = load_config(CONFIG_PATH)
    root = CONFIG_PATH.parents[1]
    for key in ("data_dir", "processed_dir", "models_dir", "reports_dir"):
        cfg["paths"][key] = str(root / cfg["paths"][key])
    set_seed(cfg["seed"])
    models_dir = Path(cfg["paths"]["models_dir"])
    model, _ = load_checkpoint(models_dir / "best.pt", torch.device("cpu"))
    scaler = LeadScaler.load(models_dir / "scaler.npz")
    thr_path = models_dir / "thresholds.json"
    thresholds = json.loads(thr_path.read_text()) if thr_path.exists() else {}
    return cfg, model, scaler, thresholds


@st.cache_data(show_spinner=False)
def test_patients(_cfg: Config) -> pd.DataFrame:
    df = load_labeled_dataframe(_cfg)
    return df[df["strat_fold"].isin(_cfg["data"]["folds"]["test"])]


@st.cache_data(show_spinner=False)
def example_patients(_cfg: Config) -> tuple[pd.DataFrame, bool]:
    """Pacientes del fold 10. Si PTB-XL no está descargado, usa los ECGs de `examples/`."""
    try:
        return test_patients(_cfg), False
    except FileNotFoundError:
        index = json.loads((EXAMPLES_DIR / "index.json").read_text(encoding="utf-8"))
        classes: list[str] = _cfg["data"]["classes"]
        rows = {
            int(ecg_id): {"age": meta["age"], "sex": meta["sex"], **{c: float(c in meta["labels"]) for c in classes}}
            for ecg_id, meta in index.items()
        }
        return pd.DataFrame.from_dict(rows, orient="index").sort_index(), True


def parse_upload(file: io.BytesIO, name: str) -> NDArray[np.float32]:
    """Lee .npy/.csv y devuelve (T, 12). Acepta (T, 12) o (12, T)."""
    if name.endswith(".npy"):
        arr = np.load(file, allow_pickle=False)
    else:
        arr = pd.read_csv(file).select_dtypes("number").to_numpy()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"se esperaba una matriz 2D, recibido {arr.shape}")
    if arr.shape[1] != 12 and arr.shape[0] == 12:
        arr = arr.T
    if arr.shape[1] != 12:
        raise ValueError(f"se esperaban 12 derivaciones, recibido {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("la señal contiene valores no numéricos")
    return arr


def run_inference(
    model: ResNet1D, scaler: LeadScaler, filtered: NDArray[np.float32]
) -> tuple[NDArray[np.float32], torch.Tensor]:
    x = scaler.transform(filtered)
    tensor = torch.from_numpy(np.ascontiguousarray(x.T)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor))[0].numpy()
    return probs, tensor


# ----------------------------------------------------------------------------- visualización
def plot_ecg(signal: NDArray[np.float32], fs: int, cam: NDArray[np.float32] | None, t: dict[str, str]) -> go.Figure:
    """Grid 6x2: izquierda extremidades (I-aVF), derecha pecho (V1-V6)."""
    time = np.arange(signal.shape[0]) / fs
    fig = make_subplots(rows=6, cols=2, shared_xaxes=True, horizontal_spacing=0.03, vertical_spacing=0.02)
    for i, name in enumerate(LEAD_NAMES):
        row, col = i % 6 + 1, i // 6 + 1
        y = signal[:, i]
        pad = 0.12 * (float(y.max() - y.min()) + 1e-6)
        y_rng = [float(y.min()) - pad, float(y.max()) + pad]
        if cam is not None:
            fig.add_trace(
                go.Heatmap(
                    z=[cam, cam], x=time, y=y_rng, zmin=0, zmax=1, showscale=False, hoverinfo="skip", zsmooth="best",
                    colorscale=[[0, f"rgba({t['accent_rgb']},0)"], [1, f"rgba({t['accent_rgb']},0.5)"]],
                ),
                row=row, col=col,
            )
        fig.add_trace(
            go.Scatter(x=time, y=y, mode="lines", line={"color": t["ecg"], "width": 1.1}, showlegend=False,
                       hovertemplate=f"{name}: %{{y:.2f}} mV · %{{x:.1f}} s<extra></extra>"),
            row=row, col=col,
        )
        fig.update_yaxes(range=y_rng, showticklabels=False, showgrid=True, gridcolor=t["grid"], zeroline=False,
                         row=row, col=col)
        fig.update_xaxes(showgrid=True, gridcolor=t["grid"], dtick=1, showticklabels=row == 6, zeroline=False,
                         tickfont={"size": 10, "color": t["muted"]}, row=row, col=col)
        fig.add_annotation(text=f"<b>{name}</b>", xref="x domain", yref="y domain", x=0.004, y=0.92, showarrow=False,
                           font={"size": 12, "color": t["muted"]}, xanchor="left", yanchor="top", row=row, col=col)
    fig.update_layout(
        margin={"l": 4, "r": 4, "t": 4, "b": 22}, plot_bgcolor=t["plot_bg"], paper_bgcolor="rgba(0,0,0,0)",
        autosize=True, hoverlabel={"font_size": 12},
    )
    return fig


def results_panel(
    probs: NDArray[np.float32], thresholds: dict[str, float], classes: list[str], truth: list[str] | None
) -> str:
    detected = [c for c, p in zip(classes, probs, strict=True) if p >= thresholds.get(c, 0.5)]
    findings = [c for c in detected if c != "NORM"]
    if findings:
        names = ", ".join(inline_name(c) for c in findings)
        verdict = f"Posibles señales de: {names}."
    elif "NORM" in detected:
        verdict = "El ECG parece normal."
    else:
        verdict = "Resultado poco claro: ninguna opción destaca."

    if truth is not None:
        real = ", ".join(CLASS_TEXT[c][0] for c in truth)
        same = set(truth) == set(detected)
        lead = "Coincide con el" if same else "Difiere del"
        truth_html = f'<div class="truth">{lead} diagnóstico de los médicos: <b>{html.escape(real)}</b></div>'
    else:
        truth_html = '<div class="truth">ECG subido por el usuario: no hay diagnóstico de referencia.</div>'

    rows = []
    for c, p in zip(classes, probs, strict=True):
        name, desc = CLASS_TEXT[c]
        thr = thresholds.get(c, 0.5)
        on = "on" if p >= thr else ""
        rows.append(
            f'<div class="row {on}"><div class="row-head"><span class="name">{name}</span>'
            f'<span class="pct">{p:.0%}</span></div><div class="row-desc">{desc}</div>'
            f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div>'
            f'<div class="tick" style="left:{thr * 100:.1f}%"></div></div></div>'
        )
    return (
        '<div class="panel"><div class="verdict-label">Lectura del modelo</div>'
        f'<div class="verdict">{html.escape(verdict)}</div>{truth_html}{"".join(rows)}'
        '<div class="legend">La marca vertical es el punto a partir del cual el modelo da la señal por detectada.</div>'
        '<div class="notice">Herramienta de investigación. No sustituye el criterio de un médico.</div></div>'
    )


HELP_MD = """
**¿Qué es un ECG?** Un registro de la electricidad del corazón durante 10 segundos. Cada pico es un latido.

**¿Por qué hay 12 líneas?** Son 12 «puntos de vista» del mismo corazón, como 12 cámaras en distintos lugares.
Las 6 de la izquierda miran desde los brazos y las piernas; las 6 de la derecha (V1–V6), desde el pecho.

**¿Qué hace el modelo?** Fue entrenado con unos 17.000 ECG ya diagnosticados por médicos. Aquí estima, para
cada problema, cuánto se parece este ECG a los que lo tenían. **Diagnostica lo que se ve ahora, no predice el futuro.**

**¿Y las zonas rojas?** Marcan los momentos del ECG en los que el modelo se fijó más para la opción elegida.
Valen para las 12 líneas a la vez.
"""


# ----------------------------------------------------------------------------- app
def main() -> None:
    if "dark" not in st.session_state:
        st.session_state["dark"] = False
    theme = THEMES["dark" if st.session_state["dark"] else "light"]
    inject_css(theme)

    try:
        cfg, model, scaler, thresholds = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Falta un archivo del modelo ({exc.filename}). Ejecuta `make train` y `make eval`.")
        st.stop()
    classes: list[str] = cfg["data"]["classes"]
    fs = int(cfg["data"]["sampling_rate"])
    n_samples = fs * int(cfg["data"]["duration_seconds"])

    # Cabecera
    c_brand, c_help, c_dark = st.columns([6, 1.6, 1.4], vertical_alignment="center")
    with c_brand:
        st.html('<div class="brand">Cardio<em>Lens</em></div>'
                '<div class="tagline">Lectura asistida de electrocardiogramas con inteligencia artificial</div>')
    with c_help:
        with st.popover("¿Cómo se lee?", width="stretch"):
            st.markdown(HELP_MD)
    with c_dark:
        st.toggle("Modo oscuro", key="dark")

    # Controles
    c_src, c_pick, c_rand, c_cam, c_cls = st.columns([2.2, 3, 1.3, 2.4, 2.4], vertical_alignment="bottom")
    with c_src:
        source = st.segmented_control("Origen del ECG", ["Ejemplos reales", "Subir el mío"], default="Ejemplos reales",
                                      key="source") or "Ejemplos reales"
    truth: list[str] | None = None
    filtered: NDArray[np.float32] | None = None

    if source == "Ejemplos reales":
        df, demo = example_patients(cfg)
        ids = df.index.tolist()
        if "patient" not in st.session_state:
            st.session_state["patient"] = ids[0]
        with c_rand:
            if st.button("Al azar", width="stretch"):
                st.session_state["patient"] = int(np.random.default_rng().choice(ids))
        with c_pick:
            ecg_id = st.selectbox(
                "Paciente" + (" (ejemplos incluidos)" if demo else ""), ids, key="patient",
                format_func=lambda i: f"ECG {i} · {df.loc[i, 'age']:.0f} años · {'hombre' if df.loc[i, 'sex'] == 0 else 'mujer'}",
            )
        row = df.loc[ecg_id]
        truth = [c for c in classes if row[c] == 1]
        filtered = filter_record(np.load(EXAMPLES_DIR / f"{ecg_id}.npy"), cfg) if demo else load_record(cfg, row)
    else:
        with c_pick:
            with st.popover("Elegir archivo (.npy o .csv)", width="stretch"):
                st.caption(f"Matriz de 12 derivaciones a {fs} Hz, en mV (T×12 o 12×T).")
                up = st.file_uploader("Archivo", type=["npy", "csv"], label_visibility="collapsed")
            if up is not None:
                try:
                    filtered = filter_record(parse_upload(up, up.name), cfg)
                except Exception as exc:  # noqa: BLE001 - se muestra cualquier fallo de lectura al usuario
                    st.error(f"No se pudo leer el archivo: {exc}")

    with c_cam:
        show_cam = st.toggle("Marcar dónde se fijó el modelo", value=True)
    with c_cls:
        cam_choice = st.selectbox("Explicar la opción", ["auto", *classes], disabled=not show_cam,
                                  format_func=lambda c: "La más probable" if c == "auto" else CLASS_TEXT[c][0])

    if filtered is None:
        st.html('<div class="panel" style="margin-top:1rem">Sube un archivo para empezar, o vuelve a «Ejemplos reales».</div>')
        st.stop()

    filtered = fix_length(filtered, n_samples)
    probs, tensor = run_inference(model, scaler, filtered)
    cam_class = classes[int(np.argmax(probs))] if cam_choice == "auto" else cam_choice
    cam = GradCAM1D(model)(tensor, classes.index(cam_class))[0] if show_cam else None

    left, right = st.columns([2.7, 1], gap="medium")
    with left:
        if show_cam:
            st.html(f'<div class="caption"><span class="swatch"></span>Las zonas rojas marcan los momentos en que el '
                    f'modelo se fijó más para <b>{inline_name(cam_class)}</b>. '
                    'Izquierda: brazos y piernas · Derecha: pecho.</div>')
        else:
            st.html('<div class="caption">Izquierda: brazos y piernas · Derecha: pecho · Duración: 10 segundos.</div>')
        st.plotly_chart(plot_ecg(filtered, fs, cam, theme), width="stretch", height="stretch",
                        config={"displayModeBar": False})
    with right:
        st.html(results_panel(probs, thresholds, classes, truth))


main()
