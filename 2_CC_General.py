import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.feature_selection import SelectFromModel, RFE
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="CC GENERAL Analysis",
    page_icon="💳",
    layout="wide"
)

# Judul halaman
st.title("💳 CC GENERAL - Credit Card Customer Analysis")
st.write(
    "Analisis data nasabah kartu kredit menggunakan "
    "Decision Tree Regression dan K-Means Clustering."
)

st.divider()

# Memuat dataset
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "cc_general.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset cc_general.csv tidak ditemukan di folder data.")
    st.info("Pastikan file berada di data/cc_general.csv")
    st.stop()

# Ringkasan dataset
st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Nasabah", f"{len(df):,}")

with col2:
    st.metric("Total Kolom", len(df.columns))

with col3:
    st.metric("Missing Values", f"{df.isnull().sum().sum():,}")

# Preview dataset
st.subheader("Preview Dataset")
st.dataframe(df.head(10), use_container_width=True)

# Informasi dataset
with st.expander("Lihat Informasi Dataset"):
    info_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

st.divider()


# Detail Missing Values
st.subheader("Detail Missing Values")

missing_df = pd.DataFrame({
    "Jumlah Missing": df.isnull().sum(),
    "Persentase (%)": (df.isnull().mean() * 100).round(2)
})

missing_df = missing_df[missing_df["Jumlah Missing"] > 0]
missing_df = missing_df.sort_values(
    by="Jumlah Missing",
    ascending=False
)

if not missing_df.empty:
    st.dataframe(missing_df, use_container_width=True)
else:
    st.success("Tidak ada missing values.")


# Exploratory Data Analysis
st.header("2. Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribusi PURCHASES")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df["PURCHASES"], bins=40, kde=True, ax=ax)
    ax.set_xlabel("PURCHASES")
    ax.set_ylabel("Jumlah Nasabah")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("Missing Values")

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values()

    if len(missing) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        missing.plot(kind="barh", ax=ax)
        ax.set_xlabel("Jumlah Data Kosong")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.success("Tidak ada missing values.")

# Korelasi
st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(include="number")

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)
st.pyplot(fig)
plt.close(fig)


# 3. Data Preprocessing
st.header("3. Data Preprocessing")

df_clean = df.copy()

# Mengisi missing values menggunakan median
df_clean["MINIMUM_PAYMENTS"] = df_clean["MINIMUM_PAYMENTS"].fillna(
    df_clean["MINIMUM_PAYMENTS"].median()
)

df_clean["CREDIT_LIMIT"] = df_clean["CREDIT_LIMIT"].fillna(
    df_clean["CREDIT_LIMIT"].median()
)

# Mengecek kembali missing values
remaining_missing = df_clean.isnull().sum().sum()

col1, col2 = st.columns(2)

with col1:
    st.metric("Missing Values Sebelum", f"{df.isnull().sum().sum():,}")

with col2:
    st.metric("Missing Values Sesudah", f"{remaining_missing:,}")

if remaining_missing == 0:
    st.success("Preprocessing berhasil! Semua missing values sudah ditangani.")
else:
    st.warning(f"Masih terdapat {remaining_missing} missing values.")

st.write("Dataset setelah preprocessing:")
st.dataframe(df_clean.head(), use_container_width=True)


# 4. Decision Tree Regression

st.header("4. Decision Tree Regression")

# Menghapus kolom identitas
model_df = df_clean.drop(columns=["CUST_ID"]).copy()

# Memisahkan fitur dan target
X = model_df.drop(columns=["PURCHASES"])
y = model_df["PURCHASES"]

# Membagi data: 80% training dan 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

st.write(f"Jumlah fitur awal: {X.shape[1]}")
st.write(f"Data training: {len(X_train):,} baris")
st.write(f"Data testing: {len(X_test):,} baris")

# Menyimpan hasil eksperimen
hasil_regresi = []
models_regresi = {}
preds_regresi = {}

# Fungsi evaluasi setiap skenario
def evaluasi_regresi(nama_skenario, fitur_terpilih):
    if not fitur_terpilih:
        st.warning(f"Tidak ada fitur terpilih untuk {nama_skenario}")
        return

    model = DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    )

    model.fit(X_train[fitur_terpilih], y_train)

    y_pred = model.predict(X_test[fitur_terpilih])
    y_pred_train = model.predict(X_train[fitur_terpilih])

    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    models_regresi[nama_skenario] = model
    preds_regresi[nama_skenario] = y_pred

    hasil_regresi.append({
        "Skenario": nama_skenario,
        "Jumlah Fitur": len(fitur_terpilih),
        "Fitur Terpilih": ", ".join(fitur_terpilih),
        "R2 Latih": round(r2_train, 4),
        "R2 Score": round(r2_test, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2)
    })


# -----------------------------------------
# SKENARIO 1: BASELINE
# -----------------------------------------

st.subheader("Skenario 1 - Baseline (All Features)")

fitur_baseline = list(X.columns)

evaluasi_regresi(
    "1. Baseline (All Features)",
    fitur_baseline
)

st.write(f"Jumlah fitur: {len(fitur_baseline)}")


# -----------------------------------------
# SKENARIO 2: FILTER
# -----------------------------------------

st.subheader("Skenario 2 - Filter (Correlation > 0.20)")

# Menghitung korelasi hanya dari data training
train_df = pd.concat([X_train, y_train], axis=1)
corr_matrix = train_df.corr(numeric_only=True)

korelasi_target = (
    corr_matrix["PURCHASES"]
    .drop("PURCHASES")
    .abs()
)

fitur_filter = korelasi_target[
    korelasi_target > 0.20
].index.tolist()

st.write("Fitur terpilih berdasarkan korelasi:")
st.write(fitur_filter)

evaluasi_regresi(
    "2. Filter (Correlation > 0.20)",
    fitur_filter
)


# -----------------------------------------
# SKENARIO 3: EMBEDDED
# -----------------------------------------

st.subheader("Skenario 3 - Embedded (Feature Importance)")

# Melatih model untuk mendapatkan feature importance
dt_embedded = DecisionTreeRegressor(
    max_depth=8,
    random_state=42
)

dt_embedded.fit(X_train, y_train)

bobot_fitur = pd.Series(
    dt_embedded.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

mean_imp = bobot_fitur.mean()

# Visualisasi feature importance
fig, ax = plt.subplots(figsize=(9, 6))

bobot_fitur.plot(kind="barh", ax=ax)
ax.axvline(
    mean_imp,
    linestyle="--",
    label=f"Rata-rata ({mean_imp:.4f})"
)

ax.set_title("Embedded Method - Feature Importance")
ax.set_xlabel("Importance Score")
ax.legend()

st.pyplot(fig)
plt.close(fig)

# Seleksi fitur dengan threshold mean
selector_embedded = SelectFromModel(
    dt_embedded,
    threshold="mean",
    prefit=True
)

fitur_embedded = X.columns[
    selector_embedded.get_support()
].tolist()

st.write("Fitur terpilih:")
st.write(fitur_embedded)

evaluasi_regresi(
    "3. Embedded (Feature Importance)",
    fitur_embedded
)


# -----------------------------------------
# SKENARIO 4: WRAPPER (RFE)
# -----------------------------------------

st.subheader("Skenario 4 - Wrapper (RFE Top 6 Features)")

estimator_rfe = DecisionTreeRegressor(
    max_depth=8,
    random_state=42
)

rfe_selector = RFE(
    estimator=estimator_rfe,
    n_features_to_select=6,
    step=1
)

rfe_selector.fit(X_train, y_train)

fitur_wrapper = X.columns[
    rfe_selector.support_
].tolist()

st.write("Enam fitur terpilih:")
st.write(fitur_wrapper)

# Visualisasi ranking RFE
rfe_rank = pd.Series(
    rfe_selector.ranking_,
    index=X.columns
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))

rfe_rank.plot(kind="barh", ax=ax)
ax.set_title("Wrapper Method - RFE Feature Ranking")
ax.set_xlabel("Ranking (1 = Fitur Terpilih)")

st.pyplot(fig)
plt.close(fig)

evaluasi_regresi(
    "4. Wrapper (RFE - Top 6 Fitur)",
    fitur_wrapper
)


# -----------------------------------------
# SKENARIO 5: BASELINE TANPA TARGET LEAKAGE
# -----------------------------------------

st.subheader("Skenario 5 - Baseline tanpa Target Leakage")

# Menghapus fitur yang merupakan komponen langsung dari PURCHASES
fitur_leakage = [
    "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES"
]

fitur_tanpa_leakage = [
    kolom for kolom in X.columns
    if kolom not in fitur_leakage
]

st.write("Fitur yang dikeluarkan:")
st.write(fitur_leakage)

st.write(
    f"Jumlah fitur setelah menghindari target leakage: "
    f"{len(fitur_tanpa_leakage)}"
)

evaluasi_regresi(
    "5. Baseline (Tanpa Target Leakage)",
    fitur_tanpa_leakage
)


# -----------------------------------------
# PERBANDINGAN HASIL LIMA SKENARIO
# -----------------------------------------

st.divider()
st.subheader("Perbandingan Hasil Decision Tree Regression")

hasil_df = pd.DataFrame(hasil_regresi)

st.dataframe(
    hasil_df,
    use_container_width=True,
    hide_index=True
)

# Grafik perbandingan metrik
st.subheader("Perbandingan Nilai Evaluasi")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

metrik = ["R2 Score", "RMSE", "MAE"]

for ax, kolom in zip(axes, metrik):
    ax.bar(
        hasil_df["Skenario"],
        hasil_df[kolom]
    )
    ax.set_title(kolom)
    ax.tick_params(axis="x", rotation=75)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)


# -----------------------------------------
# ACTUAL VS PREDICTED
# -----------------------------------------

st.subheader("Actual vs Predicted")

nama_model = [
    "1. Baseline (All Features)",
    "3. Embedded (Feature Importance)"
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, nama in zip(axes, nama_model):
    y_pred = preds_regresi[nama]

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.45
    )

    batas = max(y_test.max(), y_pred.max()) * 1.03

    ax.plot(
        [0, batas],
        [0, batas],
        "k--",
        label="Prediksi Ideal"
    )

    ax.set_title(nama)
    ax.set_xlabel("PURCHASES Aktual")
    ax.set_ylabel("PURCHASES Prediksi")
    ax.legend()

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)


st.divider()

st.caption("CC GENERAL | Machine Learning Project")
