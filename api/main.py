"""
api/main.py
===========
FastAPI Backend — CardioSense Heart Risk Predictor
Endpoints: /predict  /chat  /upload-report  /health

Run: uvicorn api.main:app --reload --port 8000
     (from the project root folder)
"""

import os
import io
import re
import json
import traceback
from pathlib import Path
from typing import Optional, List

import joblib
import numpy as np
import shap
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="CardioSense Heart Risk API",
    description="ML-powered cardiovascular risk prediction with SHAP explainability.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────
# Load model pipeline
# ─────────────────────────────────────────────────────────────────
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/heart_model.pkl"))
pipeline = None

def load_pipeline():
    global pipeline
    try:
        pipeline = joblib.load(MODEL_PATH)
        print(f"✅ Model loaded: {pipeline.get('model_name')}")
    except FileNotFoundError:
        print(f"⚠️  Model not found at {MODEL_PATH}. Run: python train_model.py")
        pipeline = None

load_pipeline()

# ─────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────
class PatientInput(BaseModel):
    # Core UCI features
    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=3, description="Chest pain type 0-3")
    trestbps: float = Field(120, ge=70, le=250, description="Resting BP mmHg")
    chol: float = Field(200, ge=50, le=600, description="Cholesterol mg/dl")
    fbs: int = Field(0, ge=0, le=1, description="Fasting blood sugar >120")
    restecg: int = Field(0, ge=0, le=2)
    thalach: float = Field(150, ge=60, le=220, description="Max heart rate")
    exang: int = Field(0, ge=0, le=1)
    oldpeak: float = Field(0, ge=0, le=10)
    slope: int = Field(1, ge=0, le=2)
    ca: int = Field(0, ge=0, le=4)
    thal: int = Field(2, ge=0, le=3)

    # Extended lifestyle features
    bmi: float = Field(25.0, ge=10, le=60)
    smoking_score: int = Field(0, ge=0, le=3, description="0=never 1=ex 2=occ 3=regular")
    alcohol_score: int = Field(0, ge=0, le=3, description="0=none 1=occ 2=mod 3=heavy")
    activity_score: int = Field(2, ge=0, le=4, description="0=sedentary ... 4=athlete")
    sleep_score: int = Field(2, ge=0, le=3, description="0=<5h 1=5-6h 2=7-8h 3=>9h")
    stress_level: int = Field(5, ge=1, le=10)
    diet_score: int = Field(3, ge=0, le=7, description="0=very healthy ... 7=very risky")
    family_hx: int = Field(0, ge=0, le=1)
    hypertension: int = Field(0, ge=0, le=1)
    diabetes: int = Field(0, ge=0, le=1)
    prev_heart_disease: int = Field(0, ge=0, le=1)
    high_cholesterol: int = Field(0, ge=0, le=1)
    anxiety_depression: int = Field(0, ge=0, le=1)
    symptom_chest_pain: int = Field(0, ge=0, le=1)
    symptom_shortness_breath: int = Field(0, ge=0, le=1)
    symptom_dizziness: int = Field(0, ge=0, le=1)
    symptom_fatigue: int = Field(0, ge=0, le=1)

    model_config = {"protected_namespaces": ()}


class ChatMessage(BaseModel):
    message: str
    patient_data: Optional[dict] = None
    prediction_data: Optional[dict] = None
    history: List[dict] = []
    model_config = {"protected_namespaces": ()}


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure", "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar", "restecg": "Resting ECG",
    "thalach": "Max Heart Rate", "exang": "Exercise Angina",
    "oldpeak": "ST Depression", "slope": "ST Slope",
    "ca": "Major Vessels", "thal": "Thalassemia",
    "bmi": "BMI", "smoking_score": "Smoking",
    "alcohol_score": "Alcohol", "activity_score": "Activity Level",
    "sleep_score": "Sleep Quality", "stress_level": "Stress Level",
    "diet_score": "Diet Risk", "family_hx": "Family History",
    "hypertension": "Hypertension", "diabetes": "Diabetes",
    "prev_heart_disease": "Prev. Heart Disease",
    "high_cholesterol": "High Cholesterol",
    "anxiety_depression": "Anxiety/Depression",
    "symptom_chest_pain": "Chest Pain Symptom",
    "symptom_shortness_breath": "Shortness of Breath",
    "symptom_dizziness": "Dizziness",
    "symptom_fatigue": "Fatigue"
}


def patient_to_df(data: PatientInput, feature_names: list):
    import pandas as pd
    row = {f: getattr(data, f, 0) for f in feature_names}
    return pd.DataFrame([row])


def compute_shap_top(model, X_df, feature_names: list) -> list:
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_df)
        if isinstance(sv, list):
            sv = sv[1]
        sv = sv[0]
        factors = [
            {
                "feature": feature_names[i],
                "label": FEATURE_LABELS.get(feature_names[i], feature_names[i]),
                "shap_value": round(float(sv[i]), 4),
                "direction": "increases" if sv[i] > 0 else "decreases",
                "value": float(X_df.iloc[0][feature_names[i]])
            }
            for i in range(len(feature_names))
        ]
        factors.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return factors[:8]
    except Exception as e:
        print(f"SHAP error: {e}")
        return []


def risk_message(risk_level: str, prediction: int) -> str:
    msgs = {
        "Low": "Your cardiovascular risk appears low. Keep up your healthy habits!",
        "Moderate": "Moderate risk detected. Consider lifestyle improvements and consult your doctor.",
        "High": "High risk detected. Please schedule a cardiology consultation soon.",
        "Very High": "Very high risk. Seek immediate medical attention and consult a cardiologist."
    }
    return msgs.get(risk_level, "Please consult a healthcare professional.")


# ─────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "CardioSense Heart Risk API v2.0"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "model_name": pipeline.get("model_name") if pipeline else None,
        "features": len(pipeline.get("feature_names", [])) if pipeline else 0
    }


@app.post("/predict")
def predict(data: PatientInput):
    if pipeline is None:
        raise HTTPException(503, "Model not loaded. Run: python train_model.py")

    model = pipeline["model"]
    scaler = pipeline["scaler"]
    feature_names = pipeline["feature_names"]
    numeric_cols = pipeline.get("numeric_cols", [])

    X_df = patient_to_df(data, feature_names)

    # Scale numeric features
    numeric_present = [c for c in numeric_cols if c in X_df.columns]
    X_scaled = X_df.copy()
    X_scaled[numeric_present] = scaler.transform(X_df[numeric_present])

    prediction = int(model.predict(X_scaled)[0])
    probability = float(model.predict_proba(X_scaled)[0][1])
    risk_score = int(probability * 100)

    if probability < 0.25:
        risk_level = "Low"
    elif probability < 0.55:
        risk_level = "Moderate"
    elif probability < 0.75:
        risk_level = "High"
    else:
        risk_level = "Very High"

    top_factors = compute_shap_top(model, X_scaled, feature_names)

    return {
        "prediction": prediction,
        "probability": round(probability, 4),
        "risk_level": risk_level,
        "risk_score": risk_score,
        "top_factors": top_factors,
        "model_name": pipeline["model_name"],
        "message": risk_message(risk_level, prediction),
        "recommendations": generate_recommendations(data, risk_level)
    }


def generate_recommendations(data: PatientInput, risk_level: str) -> list:
    recs = []
    urgency_map = {"Low": "ok", "Moderate": "warning", "High": "urgent", "Very High": "urgent"}
    base_urgency = urgency_map.get(risk_level, "ok")

    if data.smoking_score >= 2:
        recs.append({"title": "Quit Smoking", "text": "Smoking significantly raises heart attack risk. Seek cessation support.", "urgency": "urgent"})
    if data.bmi >= 30:
        recs.append({"title": "Manage Weight", "text": f"Your BMI of {data.bmi:.1f} is in the obese range. Even 5-10% weight loss reduces heart risk.", "urgency": "warning"})
    if data.trestbps >= 140:
        recs.append({"title": "Control Blood Pressure", "text": f"Your BP reading of {int(data.trestbps)} mmHg is elevated. Reduce salt, exercise regularly, and consult a doctor.", "urgency": "urgent"})
    if data.chol >= 240:
        recs.append({"title": "Lower Cholesterol", "text": f"Cholesterol at {int(data.chol)} mg/dL is high. Reduce saturated fats and consider medication if advised.", "urgency": "warning"})
    if data.stress_level >= 7:
        recs.append({"title": "Stress Management", "text": "High stress elevates cortisol and strains the heart. Try yoga, meditation, or therapy.", "urgency": "warning"})
    if data.activity_score <= 1:
        recs.append({"title": "Increase Physical Activity", "text": "Aim for 150 min/week of moderate activity. Even walking 30 min/day makes a significant difference.", "urgency": base_urgency})
    if data.diet_score >= 4:
        recs.append({"title": "Improve Diet", "text": "Reduce fried foods, processed meats, and added sugars. Add more vegetables, fruits, and whole grains.", "urgency": base_urgency})
    if data.sleep_score == 0:
        recs.append({"title": "Improve Sleep", "text": "Less than 5 hours of sleep increases cardiovascular risk. Aim for 7-8 hours consistently.", "urgency": "warning"})
    if data.diabetes == 1:
        recs.append({"title": "Diabetes Management", "text": "Uncontrolled diabetes damages blood vessels. Keep blood sugar in target range.", "urgency": "urgent"})
    if risk_level in ("High", "Very High"):
        recs.append({"title": "See a Cardiologist", "text": "Given your risk profile, a specialist visit is strongly recommended. Consider ECG, stress test, or echocardiogram.", "urgency": "urgent"})
    if not recs:
        recs.append({"title": "Maintain Healthy Habits", "text": "Your risk is currently low. Continue exercising, eating well, and getting regular checkups.", "urgency": "ok"})

    return recs


@app.post("/upload-report")
async def upload_report(file: UploadFile = File(...)):
    allowed = {".pdf", ".jpg", ".jpeg", ".png"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Use PDF, JPG, or PNG.")

    contents = await file.read()
    extracted = {}

    PATTERNS = {
        "age": [r"age[\s:=]*(\d+)"],
        "trestbps": [r"(?:systolic|blood pressure|bp)[\s:=]*(\d+)"],
        "chol": [r"(?:cholesterol|total chol)[\s:=]*(\d+(?:\.\d+)?)"],
        "thalach": [r"(?:max heart rate|maximum hr|peak hr)[\s:=]*(\d+)"],
        "oldpeak": [r"(?:st depression|oldpeak)[\s:=]*(\d+(?:\.\d+)?)"],
        "bmi": [r"bmi[\s:=]*(\d+(?:\.\d+)?)"],
    }

    try:
        if ext == ".pdf":
            import pdfplumber
            with pdfplumber.open(io.BytesIO(contents)) as pdf:
                full_text = " ".join(p.extract_text() or "" for p in pdf.pages).lower()
        else:
            # For images, do basic OCR (if pytesseract available) or skip
            full_text = ""

        for field, patterns in PATTERNS.items():
            for pat in patterns:
                m = re.search(pat, full_text)
                if m:
                    v = float(m.group(1))
                    extracted[field] = round(v, 1) if field in ("oldpeak", "bmi") else int(v)
                    break

    except Exception as e:
        raise HTTPException(500, f"File parsing failed: {e}")

    return {"extracted_fields": extracted, "fields_found": len(extracted),
            "message": f"Extracted {len(extracted)} field(s) from your report.",
            "filename": file.filename}


@app.post("/chat")
async def chat(body: ChatMessage):
    try:
        import anthropic
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise HTTPException(500, "ANTHROPIC_API_KEY not set in environment.")

        client = anthropic.Anthropic(api_key=api_key)

        ctx = ""
        if body.prediction_data:
            p = body.prediction_data
            ctx += f"""
=== Patient Risk Analysis ===
Risk Score: {p.get('risk_score', 'N/A')}%
Risk Level: {p.get('risk_level', 'N/A')}
Probability: {round(p.get('probability', 0)*100, 1)}%
Model Prediction: {'Heart Disease Likely' if p.get('prediction') == 1 else 'Low Risk'}
Top Risk Factors: {', '.join([f['label'] for f in p.get('top_factors', [])[:3]])}
"""
        if body.patient_data:
            ctx += f"\n=== Patient Data ===\n{json.dumps(body.patient_data, indent=2)}"

        system = f"""You are CardioBot, an empathetic AI cardiologist assistant for the CardioSense platform.
You have access to the patient's full risk analysis and health profile below.
Give clear, accurate, and empathetic responses. Always recommend consulting a real doctor for medical decisions.
Keep responses concise (2-4 sentences) unless more detail is needed.
Never diagnose — only explain risk factors and general health guidance.

{ctx}"""

        messages = body.history[-10:] + [{"role": "user", "content": body.message}]

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=800,
            system=system,
            messages=messages,
        )

        return {"reply": response.content[0].text}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Chat error: {str(e)}")
