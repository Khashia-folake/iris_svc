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
def load_data():
    raw = load_iris(as_frame=True)
    df = raw.frame
    df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in df.columns]
    df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return df, raw.target_names

df, target_names = load_data()
feature_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

# Initialize session state for model persistence across pages
if 'model' not in st.session_state:
    st.session_state.model = None
if 'test_data' not in st.session_state:
    st.session_state.test_data = None
if 'train_metrics' not in st.session_state:
    st.session_state.train_metrics = {}

# -----------------------------------------------------------------------------
# 3. Sidebar Navigation
# -----------------------------------------------------------------------------
flower_path = os.path.join(os.getcwd(), "bearded_iris.jpg")
st.sidebar.image(flower_path)
st.sidebar.title("Iris SVM Studio")
st.sidebar.caption("Sleek Machine Learning Workbench")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate Workspace",
    ["📊 1. Data Ingestion & EDA", "⚡ 2. Model Training & Explainability", "🔮 3. Prediction & Confidence"],
    index=1
)

st.sidebar.divider()
st.sidebar.info("💡 **Tip**: Train a model in Page 2 to unlock confidence scores on Page 3.")

# -----------------------------------------------------------------------------
# PAGE 1: DATA INGESTION & EDA
# -----------------------------------------------------------------------------
if page == "📊 1. Data Ingestion & EDA":
    st.markdown("""
    <div class="header-card">
        <div class="header-title">Data Exploration & Analytics</div>
        <div class="header-subtitle">Inspect the Iris dataset distributions, correlations, and target balances</div>
    </div>
    """, unsafe_allow_html=True)

    # Overview Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-value">150</div><div class="metric-label">Total Samples</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-value">4</div><div class="metric-label">Features</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-value">3</div><div class="metric-label">Classes</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-value">0</div><div class="metric-label">Missing Values</div></div>', unsafe_allow_html=True)

    st.write("")
    
    # Dataset Table Preview
    with st.expander("🔍 View Raw Dataset", expanded=False):
        st.dataframe(df, use_container_width=True)

    st.subheader("Visual Analytics Studio")
    
    chart_type = st.selectbox(
        "Choose Visualization Type",
        ["Histogram / Distribution", "Bar Chart (Aggregated)", "Pie Chart (Class Balance)", "Interactive Scatter Matrix"]
    )

    if chart_type == "Histogram / Distribution":
        col1, col2 = st.columns([1, 2])
        with col1:
            selected_feat = st.selectbox("Select Feature", feature_cols)
            bins = st.slider("Select Bin Values", 5, 30, 15)
        with col2:
            fig = px.histogram(
                df, x=selected_feat, color="species", nbins=bins, marginal="box",
                barmode="overlay", template="plotly_dark", opacity=0.7,
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Bar Chart (Aggregated)":
        col1, col2 = st.columns([1, 2])
        with col1:
            agg_feat = st.selectbox("Feature to Measure", feature_cols)
            agg_func = st.selectbox("Aggregation Method", ["Mean", "Median", "Max", "Min"])
        with col2:
            agg_df = df.groupby("species")[agg_feat].agg(agg_func.lower()).reset_index()
            
            fig = px.bar(
                agg_df, x="species", y=agg_feat, color="species",
                title=f"{agg_func} {agg_feat} per Species", template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Pie Chart (Class Balance)":
        class_counts = df['species'].value_counts().reset_index()
        class_counts.columns = ['species', 'count']
        fig = px.pie(
            class_counts, names='species', values='count', hole=0.4,
            template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Dark24
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Interactive Scatter Matrix":
        fig = px.scatter_matrix(
            df, dimensions=feature_cols, color="species",
            template="plotly_dark", height=700,
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 2: MODEL TRAINING & EXPLAINABILITY
# -----------------------------------------------------------------------------
elif page == "⚡ 2. Model Training & Explainability":
    st.markdown("""
    <div class="header-card">
        <div class="header-title">SVM Training & Hyperparameter Studio</div>
        <div class="header-subtitle">Configure parameters, train the Support Vector Machine, and inspect decision boundaries</div>
    </div>
    """, unsafe_allow_html=True)

    col_params, col_results = st.columns([1, 2])

    with col_params:
        st.subheader("⚙️ Hyperparameters")
        kernel = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], index=0)
        C_param = st.slider("Regularization (C)", 0.01, 10.0, 1.0, step=0.1)
        gamma = st.selectbox("Gamma", ["scale", "auto"])
        test_size = st.slider("Test Set Ratio", 0.1, 0.5, 0.2, step=0.05)
        random_state = st.number_input("Random Seed", value=42)

        train_btn = st.button("🚀 Train Model", use_container_width=True, type="primary")

    if train_btn or st.session_state.model is not None:
        if train_btn:
            X = df[feature_cols]
            y = df['target']
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )

            # Fit SVM model with probability estimation enabled
            clf = SVC(kernel=kernel, C=C_param, gamma=gamma, probability=True, random_state=random_state)
            clf.fit(X_train, y_train)

            preds = clf.predict(X_test)

            # Metrics
            st.session_state.model = clf
            st.session_state.test_data = (X_test, y_test, preds)
            st.session_state.train_metrics = {
                "acc": accuracy_score(y_test, preds),
                "prec": precision_score(y_test, preds, average='macro'),
                "rec": recall_score(y_test, preds, average='macro'),
                "f1": f1_score(y_test, preds, average='macro')
            }
            st.toast("SVM Model Trained Successfully!", icon="✅")

        m = st.session_state.train_metrics
        X_test, y_test, preds = st.session_state.test_data

        with col_results:
            st.subheader("🎯 Evaluation Dashboard")
            
            # Display Score Cards
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Accuracy", f"{m['acc']:.2%}")
            sc2.metric("Precision", f"{m['prec']:.2%}")
            sc3.metric("Recall", f"{m['rec']:.2%}")
            sc4.metric("F1 Score", f"{m['f1']:.2%}")

            st.divider(width=200)

            tab_cm, tab_boundary = st.tabs(["📊 Confusion Matrix", "🌌 Decision Boundary (PCA Projection)"])

            with tab_cm:
                cm = confusion_matrix(y_test, preds)
                fig_cm = px.imshow(
                    cm, text_auto=True, x=list(target_names), y=list(target_names),
                    labels=dict(x="Predicted Class", y="Actual Class"),
                    color_continuous_scale="Viridis", template="plotly_dark"
                )
                fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_cm, use_container_width=True)

            with tab_boundary:
                # Reduce to 2D using PCA for visual decision boundary
                pca = PCA(n_components=2)
                X_all = df[feature_cols]
                X_pca = pca.fit_transform(X_all)
                y_all = df['target']

                # Train lightweight visual SVM on PCA space
                visual_svm = SVC(kernel=kernel, C=C_param, gamma=gamma)
                visual_svm.fit(X_pca, y_all)

                # Create meshgrid
                x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
                y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
                xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05), np.arange(y_min, y_max, 0.05))

                Z = visual_svm.predict(np.c_[xx.ravel(), yy.ravel()])
                Z = Z.reshape(xx.shape)

                # Plot contour & scatter
                fig_boundary = go.Figure()
                fig_boundary.add_trace(go.Contour(
                    x=np.arange(x_min, x_max, 0.05),
                    y=np.arange(y_min, y_max, 0.05),
                    z=Z, showscale=False, opacity=0.3, colorscale="Viridis"
                ))
                for i, target in enumerate(target_names):
                    mask = (y_all == i)
                    fig_boundary.add_trace(go.Scatter(
                        x=X_pca[mask, 0], y=X_pca[mask, 1],
                        mode='markers', name=target, marker=dict(size=8)
                    ))

                fig_boundary.update_layout(
                    title="2D PCA Space Boundary Projection",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Principal Component 1",
                    yaxis_title="Principal Component 2"
                )
                st.plotly_chart(fig_boundary, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 3: PREDICTION & INFERENCE
# -----------------------------------------------------------------------------
elif page == "🔮 3. Prediction & Confidence":
    st.markdown("""
    <div class="header-card">
        <div class="header-title">Live Inference & Probability Explorer</div>
        <div class="header-subtitle">Input sample dimensions to calculate instant class probabilities and confidence scores</div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.model is None: # if you skipped training, use a default pre-trained model
        st.warning("⚠️ No trained model found! Defaulting to a baseline pre-trained model. Train your custom model on Page 2 for custom parameters.")
        model = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
        model.fit(df[feature_cols], df['target'])
    else:
        model = st.session_state.model

    col_input, col_output = st.columns([1, 1], gap="large")

    with col_input:
        st.subheader("📏 Feature Input Panel")
        sl = st.slider("Sepal Length (cm)", float(df.sepal_length.min()), float(df.sepal_length.max()), 5.8)
        sw = st.slider("Sepal Width (cm)", float(df.sepal_width.min()), float(df.sepal_width.max()), 3.0)
        pl = st.slider("Petal Length (cm)", float(df.petal_length.min()), float(df.petal_length.max()), 4.35)
        pw = st.slider("Petal Width (cm)", float(df.petal_width.min()), float(df.petal_width.max()), 1.3)

        input_data = np.array([[sl, sw, pl, pw]])
































    with col_output:
        st.subheader("🎯 Prediction Output")
        
        # Calculate probabilities
        probs = model.predict_proba(input_data)[0]
        pred_class_idx = np.argmax(probs)
        pred_class_name = target_names[pred_class_idx].capitalize()
        confidence = probs[pred_class_idx]

        # Display Top Result Card
        st.markdown(f"""
        <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; border-radius: 12px; padding: 20px; text-align: center;">
            <span style="color: #10b981; font-weight: 600; font-size: 14px; text-transform: uppercase;">Predicted Species</span>
            <h1 style="color: #ffffff; margin: 8px 0; font-size: 36px;">{pred_class_name}</h1>
            <span style="color: #9ca3af; font-size: 16px;">Confidence Score: <strong style="color: #34d399;">{confidence:.1%}</strong></span>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        st.write("**Probability Breakdown across Classes:**")

        # Class Probability Bar Chart
        prob_df = pd.DataFrame({
            'Species': [t.capitalize() for t in target_names],
            'Probability': probs
        })

        fig_prob = px.bar(
            prob_df, x='Probability', y='Species', orientation='h', text_auto='.1%',
            color='Probability', color_continuous_scale="Tealgrn", template="plotly_dark"
        )
        fig_prob.update_layout(
            xaxis=dict(range=[0, 1]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=260,
            showlegend=False
        )
        st.plotly_chart(fig_prob, use_container_width=True)

