"""
app.py
------
Iris Flower Classification - Streamlit Web App.

Modern AI dashboard UI that loads a pre-trained Random Forest model
from `model.pkl` and predicts the iris species from user input.

Run:
    streamlit run app.py
"""

import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from dataset_loader import load_dataset
from train_model import train_and_save, MODEL_PATH


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Custom CSS — modern AI dashboard
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
        color: #f1f5f9;
    }
    h1, h2, h3, h4 { color: #f8fafc !important; }
    .hero {
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 50%, #f59e0b 100%);
        padding: 2rem; border-radius: 1.25rem; text-align: center;
        box-shadow: 0 20px 50px -10px rgba(99,102,241,0.45);
        margin-bottom: 1.5rem;
    }
    .hero h1 { font-size: 2.6rem; margin: 0; color: white !important; }
    .hero p  { color: #f8fafc; margin-top: 0.5rem; font-size: 1.05rem; }
    .metric-card {
        padding: 1.25rem; border-radius: 1rem; color: white;
        box-shadow: 0 10px 30px -10px rgba(0,0,0,0.4);
        transition: transform .2s ease;
    }
    .metric-card:hover { transform: translateY(-4px); }
    .mc-1 { background: linear-gradient(135deg, #6366f1, #8b5cf6); }
    .mc-2 { background: linear-gradient(135deg, #06b6d4, #3b82f6); }
    .mc-3 { background: linear-gradient(135deg, #ec4899, #f43f5e); }
    .mc-4 { background: linear-gradient(135deg, #10b981, #22c55e); }
    .metric-label { font-size: 0.85rem; opacity: 0.9; }
    .metric-value { font-size: 1.8rem; font-weight: 700; margin-top: 0.25rem; }
    .pred-banner {
        background: linear-gradient(135deg, #10b981, #22c55e);
        padding: 1.5rem; border-radius: 1rem; color: white; text-align: center;
        box-shadow: 0 20px 40px -10px rgba(16,185,129,0.5);
    }
    .pred-banner h2 { color: white !important; margin: 0; font-size: 2rem; }
    .section-card {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.1);
        padding: 1.5rem; border-radius: 1rem; margin-top: 1rem;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Load model (train on first run if missing)
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load model.pkl; auto-train if it doesn't exist yet."""
    if not os.path.exists(MODEL_PATH):
        st.info("Training model for the first time…")
        return train_and_save()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def get_dataframe():
    df, features, target_names = load_dataset()
    return df, features, target_names


artifact = load_model()
model = artifact["model"]
feature_names = artifact["feature_names"]
target_names = artifact["target_names"]
accuracy = artifact["accuracy"]

df, _, _ = get_dataframe()


# ---------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🌸 Iris Flower Classification</h1>
        <p>Modern ML dashboard powered by Random Forest · Predict species from flower measurements</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Sidebar — user inputs
# ---------------------------------------------------------------------
st.sidebar.markdown("## 🎛️ Input Features")
st.sidebar.caption("Adjust the sliders to describe your flower")


def user_input() -> pd.DataFrame:
    sl = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.4, 0.1)
    sw = st.sidebar.slider("Sepal Width (cm)",  2.0, 4.5, 3.4, 0.1)
    pl = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 1.3, 0.1)
    pw = st.sidebar.slider("Petal Width (cm)",  0.1, 2.5, 0.2, 0.1)
    return pd.DataFrame([[sl, sw, pl, pw]], columns=feature_names)


input_df = user_input()

st.sidebar.markdown("---")
st.sidebar.success(
    f"**Model:** Random Forest\n\n**Accuracy:** {accuracy * 100:.2f}%"
)

# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
prediction = model.predict(input_df)[0]
proba = model.predict_proba(input_df)[0]
confidence = float(np.max(proba)) * 100

flower_images = {
    "setosa":     "https://upload.wikimedia.org/wikipedia/commons/5/56/Kosaciec_szczecinkowaty_Iris_setosa.jpg",
    "versicolor": "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
    "virginica":  "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg",
}

# ---------------------------------------------------------------------
# Metric cards
# ---------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
cards = [
    (c1, "mc-1", "🌼 Prediction", prediction.capitalize()),
    (c2, "mc-2", "🎯 Confidence", f"{confidence:.1f}%"),
    (c3, "mc-3", "📈 Model Accuracy", f"{accuracy * 100:.2f}%"),
    (c4, "mc-4", "🧪 Dataset Size", f"{len(df)} samples"),
]
for col, cls, label, value in cards:
    with col:
        st.markdown(
            f"""<div class="metric-card {cls}">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>""",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------
# Prediction details
# ---------------------------------------------------------------------
st.markdown("## 🔮 Prediction Result")
left, right = st.columns([1, 1])

with left:
    st.markdown(
        f"""<div class="pred-banner">
                <p style="margin:0;opacity:.9;">Predicted Species</p>
                <h2>Iris {prediction.capitalize()}</h2>
                <p style="margin:0;">Confidence: {confidence:.2f}%</p>
            </div>""",
        unsafe_allow_html=True,
    )
    st.markdown("#### Class Probabilities")
    proba_df = pd.DataFrame({"Species": target_names, "Probability": proba})
    st.bar_chart(proba_df.set_index("Species"))

with right:
    st.image(
        flower_images.get(prediction, flower_images["setosa"]),
        caption=f"Iris {prediction.capitalize()}",
        use_container_width=True,
    )

# ---------------------------------------------------------------------
# Downloadable report
# ---------------------------------------------------------------------
report = f"""Iris Flower Classification Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
-----------------------------------------------
Input Features:
- Sepal Length: {input_df.iloc[0, 0]} cm
- Sepal Width : {input_df.iloc[0, 1]} cm
- Petal Length: {input_df.iloc[0, 2]} cm
- Petal Width : {input_df.iloc[0, 3]} cm

Prediction : Iris {prediction.capitalize()}
Confidence : {confidence:.2f}%
Model      : Random Forest Classifier
Accuracy   : {accuracy * 100:.2f}%

Class probabilities:
""" + "\n".join([f"  - {n}: {p*100:.2f}%" for n, p in zip(target_names, proba)])

st.download_button(
    "📥 Download Prediction Report",
    data=report,
    file_name="iris_prediction_report.txt",
    mime="text/plain",
)

# ---------------------------------------------------------------------
# Dataset preview
# ---------------------------------------------------------------------
st.markdown("## 📂 Dataset Preview")
with st.expander("Show Iris dataset", expanded=False):
    st.dataframe(df, use_container_width=True)
    st.caption(f"Total rows: {len(df)} · Features: {len(feature_names)}")

# ---------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------
st.markdown("## 📊 Data Visualization")
tab1, tab2, tab3 = st.tabs(["Pairplot", "Scatter Plot", "Feature Importance"])

with tab1:
    st.caption("Pairwise relationships between features, colored by species.")
    fig = sns.pairplot(df, hue="species", palette="husl", height=2)
    st.pyplot(fig)

with tab2:
    st.caption("Petal length vs petal width — the most discriminative pair.")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df, x="petal length (cm)", y="petal width (cm)",
        hue="species", palette="husl", s=80, ax=ax,
    )
    ax.set_title("Petal Length vs Petal Width")
    st.pyplot(fig)

with tab3:
    st.caption("How much each feature contributes to the model's decisions.")
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(importance["Feature"], importance["Importance"],
            color=["#6366f1", "#06b6d4", "#ec4899", "#10b981"])
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (Random Forest)")
    st.pyplot(fig)

# ---------------------------------------------------------------------
# About
# ---------------------------------------------------------------------
st.markdown("## ℹ️ About This Project")
st.markdown(
    """
    <div class="section-card">
    <h3>🌸 What is Iris Classification?</h3>
    <p>The Iris dataset is the "Hello World" of machine learning. It contains 150 samples of
    iris flowers from three species — <b>Setosa</b>, <b>Versicolor</b>, and <b>Virginica</b> —
    each described by four measurements: sepal length, sepal width, petal length, and petal width.
    The goal is to predict the species from these measurements.</p>

    <h3>🔁 Machine Learning Workflow</h3>
    <ol>
        <li><b>Load data</b> — read the Iris dataset (<code>dataset_loader.py</code>).</li>
        <li><b>Explore</b> — visualize features and relationships.</li>
        <li><b>Split</b> — train/test split (80/20).</li>
        <li><b>Train</b> — fit a Random Forest classifier (<code>train_model.py</code>).</li>
        <li><b>Save</b> — pickle the model to <code>model.pkl</code>.</li>
        <li><b>Predict</b> — load the model in <code>app.py</code> and classify new inputs.</li>
    </ol>

    <h3>🛠️ Technologies Used</h3>
    <ul>
        <li><b>Python</b> · <b>Streamlit</b> · <b>Pandas / NumPy</b></li>
        <li><b>Matplotlib / Seaborn</b> · <b>Scikit-learn</b></li>
    </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "<p style='text-align:center;opacity:.6;margin-top:2rem;'>Built with ❤️ using Streamlit</p>",
    unsafe_allow_html=True,
)
