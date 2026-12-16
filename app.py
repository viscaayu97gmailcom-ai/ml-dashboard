
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="Machine Learning Dashboard",
    page_icon="📊",
    layout="wide"
)

# Sidebar
st.sidebar.title("ML Dashboard")
st.sidebar.write("Integrated Machine Learning Projects")

# Halaman utama
st.title("Machine Learning Dashboard")

st.subheader("Welcome to Machine Learning Dashboard")

st.write(
    """
    Selamat datang di dashboard Machine Learning.

    Dashboard ini mengintegrasikan dua proyek Machine Learning,
    yaitu CC GENERAL dan E-Commerce.
    """
)

st.divider()

# Dua proyek
col1, col2 = st.columns(2)

with col1:
    st.subheader("💳 CC GENERAL")
    st.write(
        """
        Analisis data nasabah kartu kredit menggunakan:
        - Decision Tree Regression
        - K-Means Clustering
        """
    )

with col2:
    st.subheader("🛒 E-Commerce")
    st.write(
        """
        Analisis pelanggan E-Commerce menggunakan:
        - Customer Churn Classification
        - Feature Selection
        - Model Evaluation
        """
    )

st.divider()

st.caption("Machine Learning Project Dashboard")
