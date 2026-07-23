"""
Wine Classifier - Streamlit App
--------------------------------
Lets the user manually enter the 13 chemical measurements of a wine
sample, pick which ML model to use (AdaBoost / Gradient Boosting / XGBoost),
and predicts the wine's class on button click.

This app imports its data-loading and model-training logic directly from
YOUR file, `wine_dataset_project.py` — cleaned up into reusable functions
(load_data, train_all_models, predict_single, etc). It's the SAME file
used by `wine_dataset_project.ipynb`, so the notebook (for exploration/EDA)
and this app (for the UI) always stay in sync: retrain or tweak a model in
one place and both the notebook and the app pick up the change.

Run with:
    streamlit run wine_app.py
"""

import streamlit as st
import pandas as pd

from ML_projects.wine_dataset_project import train_pipeline, predict_single, CLASS_COLORS

# ---------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------
st.set_page_config(page_title="Wine Classifier", page_icon="🍷", layout="centered")


@st.cache_resource(show_spinner="Training models, please wait...")
def get_pipeline():
    return train_pipeline()


pipeline = get_pipeline()
models = pipeline["models"]
metrics = pipeline["metrics"].set_index("Model")
feature_names = pipeline["feature_names"]
stats = pipeline["stats"]

# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.title("🍷 Wine Classifier")
st.write(
    "Enter the chemical measurements of a wine sample, choose a model, "
    "and click **Submit** to predict the wine's class."
)

st.divider()

# --- Model selection ---------------------------------------------------
st.subheader("1. Choose a Model")
model_choice = st.radio(
    "Model",
    options=list(models.keys()),
    horizontal=True,
    label_visibility="collapsed",
)
st.caption(
    f"Test accuracy of **{model_choice}**: {metrics.loc[model_choice, 'Accuracy']:.2%}  |  "
    f"Precision: {metrics.loc[model_choice, 'Precision']:.2%}  |  "
    f"Recall: {metrics.loc[model_choice, 'Recall']:.2%}"
)

with st.expander("Compare all models"):
    st.dataframe(metrics.style.format("{:.2%}"))

st.divider()

# --- Manual feature input ----------------------------------------------
st.subheader("2. Enter Wine Measurements")

with st.form("wine_form"):
    input_values = {}
    cols = st.columns(2)

    for i, feature in enumerate(feature_names):
        col = cols[i % 2]
        f_min = float(stats.loc[feature, "min"])
        f_max = float(stats.loc[feature, "max"])
        f_mean = float(stats.loc[feature, "mean"])

        with col:
            input_values[feature] = st.number_input(
                label=feature.replace("_", " ").title(),
                min_value=round(f_min, 3),
                max_value=round(f_max, 3),
                value=round(f_mean, 3),
                format="%.3f",
            )

    submitted = st.form_submit_button("🔮 Submit & Predict", use_container_width=True)

# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
if submitted:
    model = models[model_choice]
    prediction, wine_name, proba = predict_single(model, input_values, feature_names)
    wine_color = CLASS_COLORS.get(prediction, "#666666")

    st.divider()
    st.subheader("Result")

    st.markdown(
        f"""
        <div style="padding:20px;border-radius:10px;background-color:{wine_color};
                    color:white;text-align:center;font-size:24px;font-weight:bold;">
            Predicted Wine: {wine_name}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if proba is not None:
        st.write("**Prediction confidence:**")
        proba_df = pd.DataFrame({
            "Wine Class": list(CLASS_COLORS.keys()),
            "Probability": proba,
        })
        proba_df["Wine Class"] = proba_df["Wine Class"].map(
            {0: "Red Wine", 1: "Blue Wine", 2: "Black Wine"}
        )
        proba_df = proba_df.set_index("Wine Class")
        st.bar_chart(proba_df)

    st.success(f"Model used: {model_choice}  |  Predicted class index: {prediction}")
