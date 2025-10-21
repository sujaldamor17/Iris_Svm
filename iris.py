import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load(r'C:\Users\Lenovo\Desktop\Robotronix Python ML\Machine Learning practice\Svm practice\iris_model.pkl')



# Title
st.title("🌸 Iris Species Classifier")

# Input sliders
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.2)

# Predict
input_df = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                        columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])

prediction = model.predict(input_df)[0]

# Map prediction
species_map = {0: 'Setosa 🌱', 1: 'Versicolor 🌼', 2: 'Virginica 🌺'}
st.success(f"Predicted Species: **{species_map[prediction]}**")
