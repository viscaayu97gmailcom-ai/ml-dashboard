import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from modules.utils import data_exists, load_csv, load_model, model_exists, render_plot


def render_ecommerce_page(dark: bool):
    st.title("Klasifikasi (Churn Prediction)")
    if not model_exists("ecommerce_churn.joblib"):
        st.warning("File models/ecommerce_churn.joblib belum tersedia.")
        return

    b = load_model("ecommerce_churn.joblib")
    tab_pred, tab_eval = st.tabs(["Simulasi Prediksi", "Performa Model & Feature Importance"])

    with tab_pred:
        # Slot hasil diletakkan di ATAS slider agar perubahan langsung terlihat tanpa scroll
        result_box = st.container()
        st.divider()
        st.caption(
            "Ubah nilai fitur di bawah ini; prediksi diperbarui otomatis. "
            "Catatan: model Decision Tree (max_depth=None) cenderung menghasilkan probabilitas tegas 0% atau 100%."
        )

        nilai = dict(b["defaults"])
        cols = st.columns(3)
        for i, f in enumerate(b["selected"]):
            with cols[i % 3]:
                if f in b["encoders"]:
                    opsi = list(b["encoders"][f])
                    pilih = st.selectbox(f, opsi, key=f"ec_{f}")
                    nilai[f] = int(opsi.index(pilih))
                else:
                    lo, hi, med = b["ranges"][f]
                    if b["is_int"][f]:
                        nilai[f] = st.slider(f, int(lo), int(hi), int(med), key=f"ec_{f}")
                    else:
                        nilai[f] = st.slider(f, float(lo), float(hi), float(med), key=f"ec_{f}")

        x_df = pd.DataFrame([nilai])[b["columns"]]
        x_sel = b["selector"].transform(b["scaler"].transform(x_df))
        proba = b["model"].predict_proba(x_sel)[0]
        pred = int(b["model"].predict(x_sel)[0])

        with result_box:
            r1, r2 = st.columns([1, 1.5])
            with r1:
                label = "Churned" if pred == 1 else "Not Churned"
                prob_aktif = proba[1] if pred == 1 else proba[0]
                st.metric("Hasil Prediksi", label)
                st.caption(f"Probabilitas kelas ini: {prob_aktif:.1%}")
            with r2:
                fig_prob = go.Figure(
                    go.Bar(
                        x=["Not Churned (0)", "Churned (1)"],
                        y=proba,
                        text=[f"{p:.1%}" for p in proba],
                        textposition="auto",
                    )
                )
                fig_prob.update_layout(title="Probabilitas Tiap Kelas", yaxis_range=[0, 1])
                render_plot(fig_prob, dark, height=220)

    with tab_eval:
        if data_exists("hasil_klasifikasi.csv"):
            df_hasil = load_csv("hasil_klasifikasi.csv")
            st.dataframe(df_hasil, width="stretch")
            render_plot(
                px.bar(
                    df_hasil,
                    x="Skenario",
                    y="Accuracy",
                    text="Accuracy",
                    range_y=[0.80, 0.95],
                    title="Perbandingan Akurasi Skenario",
                ),
                dark,
                height=340,
            )

        imp = pd.Series(b["model"].feature_importances_, index=b["selected"]).sort_values()
        render_plot(
            px.bar(imp, orientation="h", title="Feature Importance (Skenario 3 - Chi2 k=18)"),
            dark,
            height=480,
        )
