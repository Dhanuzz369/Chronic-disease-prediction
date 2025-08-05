import joblib
import numpy as np

model = joblib.load("models/diabetes_model.pkl")

# Safe input
sample = [[1, 95, 70, 20, 85, 22.0, 0.3, 25]]
proba = model.predict_proba(sample)[0]

print("🧠 No Disease Probability (Class 0):", round(proba[0], 4))
print("⚠️ Disease Probability (Class 1):", round(proba[1], 4))

threshold = 0.6
prediction = 1 if proba[1] >= threshold else 0
print("🎯 Prediction:", "✅ Disease Present" if prediction == 1 else "🟢 No Disease")
