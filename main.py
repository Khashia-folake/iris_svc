import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent
st.image(str(BASE_DIR / "bearded_iris.jpg"), use_container_width=True)

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Iris SVM Studio",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for modern glassmorphism aesthetic
st.markdown("""
<style>
    /* Global Font & Background tweaks */
    .main {
        background-color: #0e1117;
    }
    
    /* Header Card */
    .header-card {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #374151;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .header-title {
        color: #f3f4f6;
        font-size: 28px;
        font-weight: 700;
        margin: 0;
    }
    .header-subtitle {
        color: #9ca3af;
        font-size: 14px;
        margin-top: 4px;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(31, 41, 55, 0.6);
        border: 1px solid #374151;
        border-radius: 70px;
        padding: 16px;
        text-align: center;
        backdrop-filter: blur(8px);
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #87CEEB;
    }
    .metric-label {
        font-size: 12px;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Data Helper & Session State Setup
# -----------------------------------------------------------------------------
@st.cache_data
def ingest_data(url):
    df =pd.read_csv(url)
    col_list= df.columns.tolist()
    #df["class"] = df["class"].map({})
    return set(df["class"].values.tolist{})

data = ingest_data(url=github_dataset_url)
st.dataframe(data)


