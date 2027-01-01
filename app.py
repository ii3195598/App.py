import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    "size": [500, 700, 900, 1100, 1300, 1500],
    "price": [5, 7, 9, 11, 13, 15]
}

df = pd.DataFrame(data)

# Train ML Model
X = df[["size"]]
y = df["price"]

model = LinearRegression()
model.fit(X, y)

# App Interface
st.title("🏠 House Price Prediction AI")

st.write("Enter the size of your house")

size = st.number_input(
    "House Size",
    min_value=100,
    max_value=5000,
    value=1000
)

if st.button("Predict Price"):

    prediction = model.predict(
        pd.DataFrame({"size": [size]})
    )

    st.success(
        f"Predicted Price: {prediction[0]:.2f}"
    )
