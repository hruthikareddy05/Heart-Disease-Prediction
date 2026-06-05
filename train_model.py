"""
train_model.py
==============
Trains a heart-disease risk model using the UCI Heart Disease dataset
PLUS synthetic extended features matching the CardioSense form
(lifestyle, diet, symptoms, family history, etc.).

Run: python train_model.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, roc_auc_score, classification_report,
                              confusion_matrix, roc_curve)
from sklearn.preprocessing import StandardScaler, LabelEncoder

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  xgboost not installed — using GradientBoostingClassifier instead. Run: pip install xgboost")

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# FEATURE DEFINITIONS
# ─────────────────────────────────────────────────────────────────
CORE_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

EXTENDED_FEATURES = [
    "bmi", "smoking_score", "alcohol_score", "activity_score",
    "sleep_score", "stress_level", "diet_score", "family_hx",
    "hypertension", "diabetes", "prev_heart_disease",
    "high_cholesterol", "anxiety_depression",
    "symptom_chest_pain", "symptom_shortness_breath",
    "symptom_dizziness", "symptom_fatigue"
]

ALL_FEATURES = CORE_FEATURES + EXTENDED_FEATURES

NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "bmi",
                "smoking_score", "alcohol_score", "activity_score",
                "sleep_score", "stress_level", "diet_score"]

FEATURE_LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure", "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar", "restecg": "Resting ECG",
    "thalach": "Max Heart Rate", "exang": "Exercise Angina",
    "oldpeak": "ST Depression", "slope": "ST Slope",
    "ca": "Major Vessels", "thal": "Thalassemia",
    "bmi": "BMI", "smoking_score": "Smoking Risk",
    "alcohol_score": "Alcohol Risk", "activity_score": "Activity Level",
    "sleep_score": "Sleep Quality", "stress_level": "Stress Level",
    "diet_score": "Diet Risk Score", "family_hx": "Family History",
    "hypertension": "Hypertension", "diabetes": "Diabetes",
    "prev_heart_disease": "Previous Heart Disease",
    "high_cholesterol": "High Cholesterol Dx",
    "anxiety_depression": "Anxiety/Depression",
    "symptom_chest_pain": "Symptom: Chest Pain",
    "symptom_shortness_breath": "Symptom: Shortness of Breath",
    "symptom_dizziness": "Symptom: Dizziness",
    "symptom_fatigue": "Symptom: Fatigue"
}


# ─────────────────────────────────────────────────────────────────
# DATA LOADING + AUGMENTATION
# ─────────────────────────────────────────────────────────────────
def load_and_augment(csv_path: str = "data/heart.csv") -> pd.DataFrame:
    """Load UCI dataset and add synthetic lifestyle/family features."""
    # Try project-level heart.csv first
    if not os.path.exists(csv_path):
        alt = os.path.join(os.path.dirname(__file__), "heart.csv")
        if os.path.exists(alt):
            csv_path = alt

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded {len(df)} records from {csv_path}")
    else:
        print("⚠️  heart.csv not found — generating synthetic dataset.")
        np.random.seed(42)
        n = 600
        df = pd.DataFrame({
            "age":      np.random.randint(29, 77, n),
            "sex":      np.random.randint(0, 2, n),
            "cp":       np.random.randint(0, 4, n),
            "trestbps": np.random.randint(94, 200, n),
            "chol":     np.random.randint(126, 565, n),
            "fbs":      np.random.randint(0, 2, n),
            "restecg":  np.random.randint(0, 3, n),
            "thalach":  np.random.randint(71, 202, n),
            "exang":    np.random.randint(0, 2, n),
            "oldpeak":  np.round(np.random.uniform(0, 6.2, n), 1),
            "slope":    np.random.randint(0, 3, n),
            "ca":       np.random.randint(0, 4, n),
            "thal":     np.random.randint(0, 4, n),
            "target":   np.random.randint(0, 2, n),
        })

    # ── Synthetic extended features correlated with target ──────
    np.random.seed(42)
    n = len(df)
    target = df["target"].values

    # BMI: higher → slightly higher risk
    bmi_base = np.random.normal(27, 5, n)
    df["bmi"] = np.clip(bmi_base + target * 2, 15, 50).round(1)

    # Smoking 0-3: 0=never, 1=ex, 2=occasional, 3=regular
    smoke = np.random.randint(0, 4, n)
    df["smoking_score"] = np.clip(smoke + target * 0.5, 0, 3).astype(int)

    # Alcohol 0-3
    alc = np.random.randint(0, 4, n)
    df["alcohol_score"] = np.clip(alc + target * 0.3, 0, 3).astype(int)

    # Activity 0-4 (inverse risk): low activity → higher risk
    act = np.random.randint(0, 5, n)
    df["activity_score"] = np.clip(act - target * 0.8, 0, 4).astype(int)

    # Sleep 0-2: 0=<5h, 1=5-6h, 2=7-8h, 3=>9h
    slp = np.random.randint(0, 4, n)
    df["sleep_score"] = slp

    # Stress 1-10
    stress = np.random.randint(1, 11, n)
    df["stress_level"] = np.clip(stress + target * 1.5, 1, 10).astype(int)

    # Diet risk 0-7
    diet = np.random.randint(0, 8, n)
    df["diet_score"] = np.clip(diet + target * 1, 0, 7).astype(int)

    # Binary conditions (correlated with target)
    df["family_hx"] = (np.random.rand(n) < 0.3 + target * 0.25).astype(int)
    df["hypertension"] = (np.random.rand(n) < 0.2 + target * 0.3).astype(int)
    df["diabetes"] = (np.random.rand(n) < 0.15 + target * 0.2).astype(int)
    df["prev_heart_disease"] = (np.random.rand(n) < 0.05 + target * 0.3).astype(int)
    df["high_cholesterol"] = (np.random.rand(n) < 0.2 + target * 0.25).astype(int)
    df["anxiety_depression"] = (np.random.rand(n) < 0.15 + target * 0.15).astype(int)

    # Symptoms
    df["symptom_chest_pain"] = (np.random.rand(n) < 0.1 + target * 0.45).astype(int)
    df["symptom_shortness_breath"] = (np.random.rand(n) < 0.1 + target * 0.35).astype(int)
    df["symptom_dizziness"] = (np.random.rand(n) < 0.1 + target * 0.25).astype(int)
    df["symptom_fatigue"] = (np.random.rand(n) < 0.15 + target * 0.3).astype(int)

    print(f"✅ Extended to {len(ALL_FEATURES)} features. Rows: {n}")
    return df


# ─────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    df = df.copy().drop_duplicates()

    X = df[ALL_FEATURES]
    y = df["target"]

    # Handle missing
    for col in NUMERIC_COLS:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].median())
    for col in X.columns:
        if col not in NUMERIC_COLS:
            X[col] = X[col].fillna(0)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    numeric_present = [c for c in NUMERIC_COLS if c in X_train.columns]
    X_train_s[numeric_present] = scaler.fit_transform(X_train[numeric_present])
    X_test_s[numeric_present] = scaler.transform(X_test[numeric_present])

    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"  Target balance — Train: {dict(y_train.value_counts())} | Test: {dict(y_test.value_counts())}")
    return X_train_s, X_test_s, y_train, y_test, scaler


# ─────────────────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────────────────
def train_models(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n── Training Logistic Regression ─────────────────────────────────")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr.fit(X_train, y_train)
    lr_cv = cross_val_score(lr, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    print(f"  CV ROC-AUC: {lr_cv:.4f}")

    print("\n── Tuning Random Forest ─────────────────────────────────────────")
    rf_params = {"n_estimators": [100, 200], "max_depth": [None, 10, 15],
                 "min_samples_split": [2, 5], "max_features": ["sqrt"]}
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        rf_params, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=0
    )
    rf_grid.fit(X_train, y_train)
    rf = rf_grid.best_estimator_
    print(f"  Best params: {rf_grid.best_params_}")
    print(f"  CV ROC-AUC: {rf_grid.best_score_:.4f}")

    print("\n── Tuning XGBoost ───────────────────────────────────────────────")
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_params = {"n_estimators": [100, 200], "max_depth": [3, 5, 7],
                  "learning_rate": [0.05, 0.1, 0.2], "subsample": [0.8, 1.0]}
    xgb_grid = GridSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss",
                      scale_pos_weight=scale_pos, use_label_encoder=False),
        xgb_params, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=0
    )
    xgb_grid.fit(X_train, y_train)
    xgb = xgb_grid.best_estimator_
    print(f"  Best params: {xgb_grid.best_params_}")
    print(f"  CV ROC-AUC: {xgb_grid.best_score_:.4f}")

    return {"Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb}


def evaluate_all(models: dict, X_test, y_test) -> dict:
    results = {}
    print("\n── Evaluation Results ───────────────────────────────────────────")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        print(f"\n{name}:  Accuracy={acc:.4f}  ROC-AUC={auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))
        results[name] = {"model": model, "accuracy": acc, "auc": auc,
                          "y_pred": y_pred, "y_proba": y_proba}
    return results


def save_pipeline(best_model, scaler, model_name):
    pipeline = {
        "model": best_model,
        "scaler": scaler,
        "feature_names": ALL_FEATURES,
        "numeric_cols": NUMERIC_COLS,
        "feature_labels": FEATURE_LABELS,
        "model_name": model_name,
    }
    path = "models/heart_model.pkl"
    joblib.dump(pipeline, path)
    print(f"\n✅ Pipeline saved → {path}")
    return path


def compute_shap(model, X_test, model_name):
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_test)
        sv = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

        plt.figure(figsize=(12, 8))
        shap.summary_plot(sv, X_test, feature_names=ALL_FEATURES,
                          plot_type="bar", show=False)
        plt.title(f"SHAP Feature Importance — {model_name}", fontsize=13)
        plt.tight_layout()
        out = f"models/shap_{model_name.replace(' ', '_')}.png"
        plt.savefig(out, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"✅ SHAP plot saved → {out}")
    except Exception as e:
        print(f"⚠️  SHAP skipped: {e}")


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("═" * 58)
    print("  CardioSense ML Training")
    print("═" * 58)

    df = load_and_augment()
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    models = train_models(X_train, y_train)
    results = evaluate_all(models, X_test, y_test)

    # Pick best by AUC
    best_name = max(results, key=lambda k: results[k]["auc"])
    best_result = results[best_name]
    print(f"\n🏆 Best model: {best_name}  (AUC={best_result['auc']:.4f}  Acc={best_result['accuracy']:.4f})")

    save_pipeline(best_result["model"], scaler, best_name)
    compute_shap(best_result["model"], X_test, best_name)

    print("\n✅ Training complete! Run: uvicorn api.main:app --reload --port 8000")
