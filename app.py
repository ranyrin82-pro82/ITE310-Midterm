"""Student exam score predictor. ITE310 Midterm, Rin Rany, ID 65240028."""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures

SCORES = ["math score", "reading score", "writing score"]


@st.cache_resource
def train():
    df = pd.read_csv(Path(__file__).with_name("StudentsPerformance.csv"))
    X, y = df.drop(columns=SCORES), df[SCORES].mean(axis=1)
    model = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        VarianceThreshold(),
        Ridge(alpha=100),  # chosen by GridSearchCV in the notebook
    )
    return model.fit(X, y), X


model, X = train()
st.title("Student Exam Score Predictor")
st.caption("ITE310 Midterm · Rin Rany · ID 65240028 · University of Cambodia")

choices = {col: st.selectbox(col.capitalize(), sorted(X[col].unique())) for col in X.columns}

if st.button("Predict"):
    score = model.predict(pd.DataFrame([choices]))[0]
    st.metric("Predicted average score (0 to 100)", f"{score:.1f}")

st.warning(
    "This is a class demo trained on practice data. The model is weak "
    "(test R² 0.13, typical error about 14 points). Do not use it to judge real students."
)
