import os

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "cleveland.csv"))


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.error("Dataset not found. Run `python data/csvload.py` first to download the Cleveland dataset.")
        return pd.DataFrame()

    df = pd.read_csv(path)

    if "target" not in df.columns and "num" in df.columns:
        df = df.copy()
        df["target"] = (df["num"] > 0).astype(int)
        df.drop(columns=["num"], inplace=True)

    return df


@st.cache_resource
def build_model(df: pd.DataFrame) -> Pipeline:
    X = df.drop(columns=["target"])
    y = df["target"]

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(random_state=42, n_estimators=100)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def user_input_features(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Patient parameters")

    def slider(name, min_value, max_value, default):
        return st.sidebar.slider(name, min_value, max_value, value=default)

    def selectbox(name, options, index):
        labels = list(options.keys())
        choice = st.sidebar.selectbox(name, labels, index=index)
        return options[choice]

    age = slider("Age", 20, 90, int(df["age"].median()))
    sex = selectbox("Sex", {"Female": 0, "Male": 1}, 1)
    cp = selectbox(
        "Chest pain type",
        {
            "Typical angina": 1,
            "Atypical angina": 2,
            "Non-anginal pain": 3,
            "Asymptomatic": 4,
        },
        0,
    )
    trestbps = slider("Resting blood pressure", 80, 200, int(df["trestbps"].median()))
    chol = slider("Cholesterol", 100, 400, int(df["chol"].median()))
    fbs = selectbox("Fasting blood sugar > 120 mg/dl", {"No": 0, "Yes": 1}, 0)
    restecg = selectbox(
        "Resting ECG",
        {"Normal": 0, "ST-T abnormality": 1, "Left ventricular hypertrophy": 2},
        0,
    )
    thalach = slider("Max heart rate achieved", 60, 220, int(df["thalach"].median()))
    exang = selectbox("Exercise-induced angina", {"No": 0, "Yes": 1}, 0)
    oldpeak = st.sidebar.slider("ST depression induced by exercise", 0.0, 6.0, float(df["oldpeak"].median()), step=0.1)
    slope = selectbox("Slope of ST segment", {"Upsloping": 1, "Flat": 2, "Downsloping": 3}, 0)
    ca = selectbox(
        "Number of major vessels colored by fluoroscopy",
        {"0": 0, "1": 1, "2": 2, "3": 3},
        0,
    )
    thal = selectbox(
        "Thalassemia",
        {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7},
        0,
    )

    data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
    return pd.DataFrame([data])


def main():
    st.title("Heart Disease Prediction App")
    st.write(
        "This app predicts whether a patient is likely to have heart disease based on the UCI Cleveland dataset."
    )

    df = load_data(DATA_PATH)
    if df.empty:
        return

    st.sidebar.write("## Dataset sample")
    st.sidebar.write(df.head())

    model = build_model(df)

    st.write("### Dataset overview")
    st.write(df.describe())

    input_df = user_input_features(df)
    st.write("### Patient input")
    st.write(input_df)

    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0][1]

    st.write("### Prediction")
    st.write("**Heart disease likely**" if prediction == 1 else "**No heart disease predicted**")
    st.write(f"Probability of disease: {prediction_proba:.2f}")

    if st.button("Evaluate model"):
        X = df.drop(columns=["target"])
        y = df["target"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        y_pred = model.predict(X_test)
        st.write(f"Accuracy on test set: {accuracy_score(y_test, y_pred):.2f}")


if __name__ == "__main__":
    main()
