import numpy as np
import plotly.express as px
import streamlit as st
from modules.utils import data_exists, load_csv, render_plot


def _render_dataset_eda(filename: str, is_churn: bool, dark: bool):
    if not data_exists(filename):
        st.warning(f"File data/{filename} belum ditemukan.")
        return

    df = load_csv(filename)

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    c2.metric("Jumlah Kolom", df.shape[1])
    c3.metric("Missing Value", f"{int(df.isna().sum().sum()):,}")

    if is_churn and "Churned" in df.columns:
        dist = (
            df["Churned"]
            .value_counts()
            .rename({0: "Not Churned", 1: "Churned"})
            .reset_index()
        )
        dist.columns = ["Kelas", "Jumlah"]
        render_plot(
            px.pie(
                dist,
                names="Kelas",
                values="Jumlah",
                hole=0.45,
                title="Distribusi Kelas Target (Churned)",
            ),
            dark,
            height=340,
        )

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if num_cols:
        kolom = st.selectbox("Pilih Kolom Numerik", num_cols, key=f"hist_{filename}")
        render_plot(
            px.histogram(df, x=kolom, nbins=40, title=f"Distribusi {kolom}"),
            dark,
            height=340,
        )
        render_plot(
            px.imshow(
                df[num_cols].corr(),
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation Heatmap",
            ),
            dark,
            height=460,
        )

    st.subheader("Cuplikan Data")
    st.dataframe(df.head(50), width="stretch")


def render_eda_page(dark: bool):
    st.title("Overview & EDA")
    st.write(
        "Dashboard ini mengintegrasikan analisis **Klasifikasi** (prediksi churn pelanggan), "
        "**Clustering** (segmentasi nasabah K-Means), dan **Regresi** (estimasi total pembelian)."
    )

    tab_clf, tab_cc = st.tabs([
        "Data Klasifikasi (Customer Churn)",
        "Data Clustering & Regresi (Nasabah)",
    ])
    with tab_clf:
        _render_dataset_eda("ecommerce.csv", is_churn=True, dark=dark)
    with tab_cc:
        _render_dataset_eda("cc_general.csv", is_churn=False, dark=dark)
