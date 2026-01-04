
import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Page config
st.set_page_config(page_title="Iris Flower Predictor", page_icon="🌸")

st.title("🌸 Iris Flower Prediction App")
st.write("Enter flower measurements to predict the Iris species.")

# Load Iris dataset (for target names)
iris = load_iris()
target_names = iris.target_names

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("iris_random_forest_model.pkl")

model = load_model()

# Sidebar inputs
st.sidebar.header("🌼 Input Features")

sepal_length = st.sidebar.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.1
)
sepal_width = st.sidebar.slider(
    "Sepal Width (cm)", 2.0, 4.5, 3.5
)
petal_length = st.sidebar.slider(
    "Petal Length (cm)", 1.0, 7.0, 1.4
)
petal_width = st.sidebar.slider(
    "Petal Width (cm)", 0.1, 2.5, 0.2
)

# Create input array
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# Predict button
if st.button("🔍 Predict"):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    st.success(f"🌸 Predicted Iris Species: **{target_names[prediction[0]].capitalize()}**")

    st.subheader("📊 Prediction Probability")
    for i, species in enumerate(target_names):
        st.write(f"{species.capitalize()}: {prediction_proba[0][i]:.2f}")
