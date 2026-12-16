from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
PLOT_CFG = {"displayModeBar": False}


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "data" / filename)


@st.cache_resource
def load_model(filename: str) -> dict:
    return joblib.load(ROOT_DIR / "models" / filename)


def data_exists(filename: str) -> bool:
    return (ROOT_DIR / "data" / filename).exists()


def model_exists(filename: str) -> bool:
    return (ROOT_DIR / "models" / filename).exists()


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def render_plot(fig, dark: bool, height: int | None = None):
    layout_kwargs = dict(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=44, b=12),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
