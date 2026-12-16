import streamlit as st
from modules.utils import is_dark
from modules.eda_page import render_eda_page
from modules.ecommerce_page import render_ecommerce_page
from modules.cc_general_page import render_cc_general_page

st.set_page_config(
    page_title="Dashboard Machine Learning",
    layout="wide",
)


def page_overview():
    render_eda_page(is_dark())


def page_klasifikasi():
    render_ecommerce_page(is_dark())


def page_clustering():
    render_cc_general_page(is_dark(), section="klaster")


def page_regresi():
    render_cc_general_page(is_dark(), section="regresi")


pg = st.navigation([
    st.Page(page_overview, title="Overview & EDA", url_path="overview", default=True),
    st.Page(page_klasifikasi, title="Klasifikasi (Churn Prediction)", url_path="klasifikasi"),
    st.Page(page_clustering, title="Clustering", url_path="clustering"),
    st.Page(page_regresi, title="Regresi", url_path="regresi"),
])
pg.run()
