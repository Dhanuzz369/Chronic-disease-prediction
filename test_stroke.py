import joblib
import numpy as np

model = joblib.load("models/stroke_model.pkl")

# High-risk input (based on stroke dataset):
sample = [[1, 75, 1, 1, 1, 2, 0, 245.0, 38.0, 1]]
# gender=1 (male), age=75, hypertension=1, heart_disease=1, ever_married=1
# work_type=2 (e.g., private), residence=0 (urban), avg_glucose=250, BMI=40, smoking_status=1

proba = model.predict_proba(sample)[0]
threshold = 0.55
prediction = 1 if proba[1] >= threshold else 0

print("🧠 No Disease Probability:", round(proba[0], 4))
print("⚠️ Disease Probability:", round(proba[1], 4))
print("🎯 Prediction:", "✅ Disease Present" if prediction == 1 else "🟢 No Disease")
