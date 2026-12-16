import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from modules.utils import data_exists, load_csv, load_model, model_exists, render_plot


@st.cache_resource
def _build_kmeans_from_csv() -> dict:
    df = load_csv("cc_general.csv")
    fitur = ["BALANCE", "PURCHASES"]
    df_c = df[fitur].dropna().copy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df_c)
    kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(x_scaled)
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    return {
        "scaler": scaler,
        "kmeans": kmeans,
        "features": fitur,
        "centroids": centroids,
    }


@st.cache_resource
def _build_regression_from_csv() -> tuple[dict, pd.DataFrame]:
    df = load_csv("cc_general.csv")
    df_clean = df.drop(columns=["CUST_ID"], errors="ignore").copy()
    for col in ["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    x_all = df_clean.drop(columns=["PURCHASES"])
    y_all = df_clean["PURCHASES"]
    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.2, random_state=42
    )

    def _eval(nama: str, cols: list[str]):
        model = DecisionTreeRegressor(max_depth=8, random_state=42)
        model.fit(x_train[cols], y_train)
        y_pred = model.predict(x_test[cols])
        return model, {
            "Skenario": nama,
            "Jumlah Fitur": len(cols),
            "R2 Score": round(float(r2_score(y_test, y_pred)), 4),
            "RMSE": round(float(root_mean_squared_error(y_test, y_pred)), 2),
            "MAE": round(float(mean_absolute_error(y_test, y_pred)), 2),
        }

    hasil_rows = []

    # Skenario 1: Baseline (16 fitur)
    _, r1 = _eval("1. Baseline (All Features)", list(x_all.columns))
    hasil_rows.append(r1)

    # Skenario 2: Filter (|korelasi| > 0.20)
    corr_target = pd.concat([x_train, y_train], axis=1).corr()["PURCHASES"].drop("PURCHASES").abs()
    fitur_filter = corr_target[corr_target > 0.20].index.tolist()
    _, r2 = _eval("2. Filter (Correlation > 0.20)", fitur_filter)
    hasil_rows.append(r2)

    # Skenario 3: Embedded (Feature Importance > mean)
    dt_emb = DecisionTreeRegressor(max_depth=8, random_state=42).fit(x_train, y_train)
    sel_emb = SelectFromModel(dt_emb, threshold="mean", prefit=True)
    fitur_emb = x_all.columns[sel_emb.get_support()].tolist()
    model_emb, r3 = _eval("3. Embedded (Feature Importance)", fitur_emb)
    hasil_rows.append(r3)

    # Skenario 4: Wrapper (RFE top 6)
    est_rfe = DecisionTreeRegressor(max_depth=8, random_state=42)
    rfe = RFE(estimator=est_rfe, n_features_to_select=6, step=1).fit(x_train, y_train)
    fitur_wrap = x_all.columns[rfe.support_].tolist()
    _, r4 = _eval("4. Wrapper (RFE - Top 6 Fitur)", fitur_wrap)
    hasil_rows.append(r4)

    bundle = {
        "model": model_emb,
        "features": fitur_emb,
        "ranges": {
            c: (float(x_all[c].min()), float(x_all[c].max()), float(x_all[c].median()))
            for c in fitur_emb
        },
    }
    return bundle, pd.DataFrame(hasil_rows)


def _build_cluster_scatter(
    df_plot: pd.DataFrame,
    fitur: list[str],
    centroids: np.ndarray,
    title: str,
    new_point=None,
):
    fig = px.scatter(
        df_plot,
        x=fitur[0],
        y=fitur[1],
        color="Cluster",
        category_orders={"Cluster": sorted(df_plot["Cluster"].unique())},
        opacity=0.65,
        title=title,
        render_mode="svg",  # Wajib SVG agar titik klaster tidak menimpa bintang centroid
    )
    fig.add_trace(
        go.Scatter(
            x=centroids[:, 0],
            y=centroids[:, 1],
            mode="markers",
            name="Centroid",
            marker=dict(
                symbol="star",
                size=18,
                color="#f59e0b",
                line=dict(width=1.5, color="#18181b"),
            ),
        )
    )
    if new_point is not None:
        fig.add_trace(
            go.Scatter(
                x=[new_point[0]],
                y=[new_point[1]],
                mode="markers",
                name="Nasabah Baru",
                marker=dict(
                    symbol="diamond",
                    size=15,
                    color="#ef4444",
                    line=dict(width=1.5, color="#ffffff"),
                ),
            )
        )
    return fig


def render_cc_general_page(dark: bool, section: str = "klaster"):
    if not data_exists("cc_general.csv"):
        st.warning("File data/cc_general.csv belum tersedia.")
        return

    df_raw = load_csv("cc_general.csv")
    if section == "klaster":
        _render_klaster(df_raw, dark)
    else:
        _render_regresi(df_raw, dark)


def _render_klaster(df_raw: pd.DataFrame, dark: bool):
    st.title("Clustering (K-Means, k = 5)")

    if model_exists("cc_kmeans.joblib"):
        bundle = load_model("cc_kmeans.joblib")
    else:
        bundle = _build_kmeans_from_csv()

    fitur = bundle["features"]
    df_c = df_raw[fitur].dropna().copy()
    df_c["Cluster"] = bundle["kmeans"].predict(bundle["scaler"].transform(df_c[fitur])).astype(str)
    centroids = bundle["centroids"]

    tab_vis, tab_sim = st.tabs(["Visualisasi & Profil Klaster", "Cek Klaster Nasabah Baru"])

    with tab_vis:
        fig = _build_cluster_scatter(
            df_c,
            fitur,
            centroids,
            title="Sebaran Klaster Nasabah Kartu Kredit & Centroid",
        )
        render_plot(fig, dark, height=460)

        st.subheader("Profil Rata-Rata Tiap Klaster")
        profil = (
            df_c.groupby("Cluster")
            .agg(
                Jumlah_Nasabah=(fitur[0], "count"),
                Rata_BALANCE=(fitur[0], "mean"),
                Rata_PURCHASES=(fitur[1], "mean"),
            )
            .round(2)
            .reset_index()
        )
        st.dataframe(profil, width="stretch", hide_index=True)

    with tab_sim:
        result_box = st.container()
        st.divider()
        st.caption("Geser slider di bawah ini untuk melihat posisi klaster nasabah secara otomatis.")

        c1, c2 = st.columns(2)
        bal = c1.slider(
            "BALANCE (Saldo Kartu Kredit)",
            0.0,
            float(df_c[fitur[0]].max()),
            float(df_c[fitur[0]].median()),
            key="cl_balance",
        )
        pur = c2.slider(
            "PURCHASES (Total Pembelian)",
            0.0,
            float(df_c[fitur[1]].max()),
            float(df_c[fitur[1]].median()),
            key="cl_purchases",
        )

        df_baru = pd.DataFrame([[bal, pur]], columns=fitur)
        klaster_baru = int(bundle["kmeans"].predict(bundle["scaler"].transform(df_baru))[0])
        anggota_klaster = df_c[df_c["Cluster"] == str(klaster_baru)]

        with result_box:
            m1, m2, m3 = st.columns(3)
            m1.metric("Hasil Klaster", f"Klaster {klaster_baru}")
            m2.metric("Rata-Rata BALANCE Klaster", f"{anggota_klaster[fitur[0]].mean():,.2f}")
            m3.metric("Rata-Rata PURCHASES Klaster", f"{anggota_klaster[fitur[1]].mean():,.2f}")

        fig_sim = _build_cluster_scatter(
            df_c,
            fitur,
            centroids,
            title=f"Posisi Nasabah Baru (Klaster {klaster_baru})",
            new_point=(bal, pur),
        )
        render_plot(fig_sim, dark, height=400)


def _render_regresi(df_raw: pd.DataFrame, dark: bool):
    st.title("Regresi (Prediksi PURCHASES)")

    need_reg_model = not model_exists("cc_regression.joblib")
    need_reg_csv = not data_exists("hasil_regresi.csv")
    if need_reg_model or need_reg_csv:
        built_bundle, built_hasil = _build_regression_from_csv()

    bundle = built_bundle if need_reg_model else load_model("cc_regression.joblib")
    df_hasil = built_hasil if need_reg_csv else load_csv("hasil_regresi.csv")

    tab_pred, tab_eval = st.tabs(["Simulasi Prediksi", "Perbandingan 4 Skenario"])

    with tab_pred:
        result_box = st.container()
        st.divider()
        st.caption(
            "Geser slider di bawah ini untuk memperbarui estimasi PURCHASES secara otomatis "
            "(Skenario Embedded: Decision Tree max_depth=8)."
        )

        nilai_input = {}
        cols = st.columns(len(bundle["features"]))
        for idx, fitur in enumerate(bundle["features"]):
            lo, hi, med = bundle["ranges"][fitur]
            with cols[idx]:
                nilai_input[fitur] = st.slider(
                    fitur,
                    min_value=float(lo),
                    max_value=float(hi),
                    value=float(med),
                    key=f"reg_{fitur}",
                )

        df_in = pd.DataFrame([nilai_input])[bundle["features"]]
        prediksi = float(bundle["model"].predict(df_in)[0])

        with result_box:
            st.metric("Hasil Prediksi PURCHASES", f"{prediksi:,.2f}")

    with tab_eval:
        st.dataframe(df_hasil, width="stretch", hide_index=True)
        render_plot(
            px.bar(
                df_hasil,
                x="Skenario",
                y="R2 Score",
                text="R2 Score",
                range_y=[0.85, 1.0],
                title="Perbandingan R2 Score Antar Skenario",
            ),
            dark,
            height=360,
        )
