import os
import pandas as pd
import numpy as np
import streamlit as st


github_dataset_url =(
    "https://raw.githubusercontent.com/plotly/datasets/refs/heads/master/iris-data.csv"
    )

def ingest_data(url):
    df =pd.read_csv(url)
    return df

data = ingest_data(url=github_dataset_url)

st.title("iris Model Serving :sunglasses::fire::fire:")

st.set_page_config(
    page_title="IRIS SVM(Support Vectore Machine) studio",
    page_icon ="🌸",
    layout="wide",
    initial_sidebar_state= "expanded"
)
# set a custom styling for modern glassmorphism
st.markdown(
    """
    <style>
/* Global Font & Background tweaks */

    .main{
        background-color :  #0e1117; 
     }
     /*Header*/
     .header-card{
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        padding: 24px;
        border-radius:14px;
        border: 1px solid #374153;
        margin-bottom : 24px,
        box-shadow: 0 4px 20px rgba(0,0, 0.3)


     }
.header-title{
    color: #f3f4f6;
    font-size: 28px,
    font_weight: 700;
    margin: 0;

}
.header_-subtitle{
   color: #9cas3af:
   font-size: 14px; 
   margin-top: 4px
}
    </style>
""",unsafe_allow_html=True
)

@st.cache_data
def ingest_data(url):
    df =pd.read_csv(url)
    col_list= df.columns.tolist()
    #df["class"] = df["class"].map({})
    return set(df["class"].values.tolist{})

data = ingest_data(url=github_dataset_url)
st.dataframe(data)


