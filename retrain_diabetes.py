import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# ========== 1. Load the dataset ==========
df = pd.read_csv("data/diabetes.csv")
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ========== 2. Preprocessing ==========
# Impute missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ========== 3. Apply SMOTE with lighter oversampling ==========
# Only boost minority class to 60% of majority, not 100%
smote = SMOTE(sampling_strategy=0.6, random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# ========== 4. Train-test split ==========
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# ========== 5. Train the model ==========
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ========== 6. Evaluate the model ==========
y_pred = model.predict(X_test)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))
print("🧩 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ========== 7. Save the model ==========
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/diabetes_model.pkl")
print("\n✅ Model retrained and saved as: models/diabetes_model.pkl")
