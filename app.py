from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IMDB High-Rated Predictor", page_icon="🎬")


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "imdb_model.joblib")


bundle = load_bundle()
model = bundle["model"]
columns = bundle["columns"]   # exact column order used in training
genres = bundle["genres"]     # the 21 genre columns

# ---------------------------------------------------------------- header
st.title("🎬 Will this film be rated 8.0 or higher?")
st.caption(
    "Educational machine-learning project: a Logistic Regression model trained on the "
    "IMDB Top 1000 Movies dataset. It is a learning demo, not a real rating predictor."
)

# ---------------------------------------------------------------- inputs
st.subheader("Film details")

col1, col2 = st.columns(2)
year = col1.number_input("Release year", min_value=1900, max_value=2030, value=2000, step=1)
runtime = col2.number_input("Runtime (minutes)", min_value=30, max_value=400, value=120, step=1)
votes = col1.number_input("Number of IMDB votes", min_value=0, max_value=5_000_000, value=100_000, step=1000)

know_meta = st.checkbox("I know the Metascore", value=True)
meta = st.slider("Metascore", 0, 100, 70) if know_meta else np.nan

know_gross = st.checkbox("I know the gross revenue", value=True)
gross = (
    st.number_input("Gross revenue (USD)", min_value=0.0, max_value=3.0e9, value=5.0e7, step=1.0e6, format="%.0f")
    if know_gross
    else np.nan
)

chosen = st.multiselect("Genres (pick one or more)", genres)

st.caption("If you leave the Metascore or the gross revenue unknown, the model fills them with the typical (median) value from the training data.")

# ---------------------------------------------------------------- prediction
if st.button("Predict", type="primary"):
    if not chosen:
        st.warning("Please select at least one genre.")
    else:
        row = {
            "Released_Year": year,
            "Runtime": runtime,
            "Meta_score": meta,
            "No_of_Votes": votes,
            "Gross": gross,
        }
        for g in genres:
            row[g] = int(g in chosen)

        X_new = pd.DataFrame([row])[columns]
        proba = float(model.predict_proba(X_new)[0, 1])

        st.subheader("Result")
        st.metric("Probability of being high-rated (IMDB rating of 8.0 or more)", f"{proba:.0%}")
        st.progress(proba)

        if proba >= 0.5:
            st.success("Prediction: High-rated (8.0 or above)")
        else:
            st.info("Prediction: Not high-rated (below 8.0)")

        st.caption(
            "The model reached about 0.73 accuracy on unseen films, so roughly one prediction "
            "in four is wrong. All films in the dataset are already in the IMDB top 1000."
        )

# ---------------------------------------------------------------- about
with st.expander("About the model and the experiments"):
    st.write(
        "Both Logistic Regression and a linear SVM were trained and tuned with 5-fold "
        "cross-validation. The deployed model is Logistic Regression with log-transformed "
        "votes and gross revenue and multi-hot genre encoding."
    )
    results = pd.DataFrame(
        [
            ["Baseline (tuned)", "Logistic Regression", 0.627, 0.745, 0.709],
            ["Baseline (tuned)", "SVM (linear)", 0.632, 0.740, 0.694],
            ["Log + multi-hot genres", "Logistic Regression", 0.637, 0.730, 0.682],
            ["Log + multi-hot genres", "SVM (linear)", 0.625, 0.705, 0.647],
            ["Log + multi-hot + Director_Count", "Logistic Regression", 0.636, 0.715, 0.667],
            ["Log + multi-hot + Director_Count", "SVM (linear)", 0.629, 0.710, 0.651],
        ],
        columns=["Setup", "Model", "CV F1", "Test accuracy", "Test F1"],
    )
    st.dataframe(results, hide_index=True)
    st.write("Majority-class baseline accuracy: 0.537.")

st.divider()
st.caption("Academic demonstration only. Built with Python, scikit-learn and Streamlit.")
