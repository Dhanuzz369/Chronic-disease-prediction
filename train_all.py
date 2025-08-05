import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt

# ========== Setup ==========
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ========== Simplified Training Function ==========
def simple_train(df, target_col, name, drop_cols=[]):
    print(f"\n🧠 Training model for: {name}")

    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)

    df = df.dropna(subset=[target_col])

    if df[target_col].dtype == 'object':
        df[target_col] = LabelEncoder().fit_transform(df[target_col])

    y = df[target_col]
    X = df.drop(columns=[target_col])

    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = pd.DataFrame(SimpleImputer(strategy='mean').fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    model_path = f"models/{name}_model.pkl"
    joblib.dump(model, model_path)

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(f"reports/{name}_report.csv")

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name.capitalize()} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"plots/{name}_conf_matrix.png")
    plt.clf()

    print(f"✅ {name.capitalize()} model trained and saved to {model_path}")

# ========== 1. Stroke ==========
print("\n🧠 Training model for: stroke")

df_stroke = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
df_stroke.drop(columns=["id"], inplace=True)

for col in df_stroke.columns:
    if df_stroke[col].dtype == 'object':
        df_stroke[col] = LabelEncoder().fit_transform(df_stroke[col].astype(str))

X = df_stroke.drop("stroke", axis=1)
y = df_stroke["stroke"]

X = pd.DataFrame(SimpleImputer(strategy='mean').fit_transform(X), columns=X.columns)

X_res, y_res = SMOTE(sampling_strategy=0.3, random_state=42).fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

joblib.dump(model, "models/stroke_model.pkl")
print("✅ Stroke model trained and saved to models/stroke_model.pkl")

y_pred = model.predict(X_test)
report = classification_report(y_test, y_pred, output_dict=True)
pd.DataFrame(report).transpose().to_csv("reports/stroke_report.csv")

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds')
plt.title("Stroke Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("plots/stroke_conf_matrix.png")
plt.clf()

# ========== 2. Diabetes ==========
df_diabetes = pd.read_csv("data/diabetes.csv")
simple_train(df_diabetes, target_col="Outcome", name="diabetes")
