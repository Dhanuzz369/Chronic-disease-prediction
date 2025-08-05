import os
import numpy as np
import joblib

# Load saved model and preprocessing tools
model = joblib.load("models/RandomForest.pkl")

# Optional: load preprocessing tools if available
imputer = joblib.load("models/imputer.pkl") if os.path.exists("models/imputer.pkl") else None
scaler = joblib.load("models/scaler.pkl") if os.path.exists("models/scaler.pkl") else None

# Sample test input (numeric format)
# Example features: [BMI, Smoking, AlcoholDrinking, Stroke, PhysicalHealth, MentalHealth, DiffWalking, Sex, AgeCategory, Race, Diabetic, PhysicalActivity, GenHealth, SleepTime, Asthma, KidneyDisease, SkinCancer]
user_input = [
    22.5,  # BMI
    0,     # Smoking (Yes)
    0,     # AlcoholDrinking (No)
    0,     # Stroke (No)
    2.0,   # PhysicalHealth
    0.0,   # MentalHealth
    0,     # DiffWalking (No)
    0,     # Sex (Female)
    2,    # AgeCategory (e.g., 10 = 65-69)
    1,     # Race (e.g., 3 = White)
    0,     # Diabetic (No)
    1,     # PhysicalActivity (Yes)
    4,     # GenHealth (Very good)
    8,     # SleepTime (hours)
    0,     # Asthma (No)
    0,     # KidneyDisease (No)
    0      # SkinCancer (No)
]

# Preprocess input
user_array = np.array([user_input])

if imputer:
    user_array = imputer.transform(user_array)

if scaler:
    user_array = scaler.transform(user_array)

# Predict
prediction = model.predict(user_array)[0]
result = "Yes (Heart Disease Detected)" if prediction == 1 else "No (Healthy)"

print("\n🧪 Test Prediction Result:", result)
