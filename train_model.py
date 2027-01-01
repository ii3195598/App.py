import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression

# Training data
data = {
    "size": [500, 700, 900, 1100, 1300, 1500],
    "price": [5, 7, 9, 11, 13, 15]
}

df = pd.DataFrame(data)

# Prepare dataset
X = df[["size"]]
y = df["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "house_model.pkl")

print("Model successfully saved!")
