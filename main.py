import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

from keras.models import Sequential
from keras.layers import Dense
from keras.utils import to_categorical
from keras import Input

# Paths
data_path = "data/heart_2020_cleaned.csv"
models_dir = "models"
reports_dir = "reports"
plots_dir = "plots"

os.makedirs(models_dir, exist_ok=True)
os.makedirs(reports_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

# Load and preprocess dataset
df = pd.read_csv(data_path)
df['HeartDisease'] = df['HeartDisease'].map({'Yes': 1, 'No': 0})

# Remove SkinCancer from features
if "SkinCancer" in df.columns:
    df.drop(columns=["SkinCancer"], inplace=True)

# Encode categorical columns
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = LabelEncoder().fit_transform(df[col])

X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

scaler = StandardScaler()
X = scaler.fit_transform(X)

smote = SMOTE()
X_res, y_res = smote.fit_resample(X, y)

# Save preprocessing
joblib.dump(imputer, f"{models_dir}/imputer.pkl")
joblib.dump(scaler, f"{models_dir}/scaler.pkl")

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Train models
models = {
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "XGBoost": XGBClassifier(eval_metric='logloss')
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    joblib.dump(model, f"{models_dir}/{name}.pkl")
    report = classification_report(y_test, y_pred, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(f"{reports_dir}/{name}_report.csv")

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{plots_dir}/{name}_conf_matrix.png")
    plt.clf()

# Train ANN
ann = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(2, activation='softmax')
])
ann.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
ann.fit(X_train, to_categorical(y_train), epochs=20, batch_size=32, verbose=0)
ann.save(f"{models_dir}/ann_model.h5")

print("\n✅ All models trained and saved successfully!")
