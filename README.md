# 🫀 CardioSense — Early Heart Risk Analyzer

**AI-powered cardiovascular risk assessment with machine learning, SHAP explainability, and an AI health advisor chatbot.**

---

## 🗂️ Project Structure

```
heart_risk_project/
│
├── train_model.py          ← ML training (RF + XGBoost + LR)
├── requirements.txt        ← Python dependencies
├── .env.example            ← Environment variable template
│
├── api/
│   ├── __init__.py
│   └── main.py             ← FastAPI backend (predict / chat / upload)
│
├── frontend/
│   └── index.html          ← Full single-page app (no build step needed)
│
├── data/
│   └── heart.csv           ← Place UCI Heart Disease dataset here
│
└── models/
    └── heart_model.pkl     ← Generated after training (auto-created)
```

---

## ⚡ Quick Start (3 Steps)

### Step 1 — Install Python dependencies

```bash
cd heart_risk_project
pip install -r requirements.txt
```

> Requires Python 3.9+. Use a virtual environment for cleanliness:
> ```bash
> python -m venv venv
> source venv/bin/activate    # macOS/Linux
> venv\Scripts\activate       # Windows
> pip install -r requirements.txt
> ```

---

### Step 2 — Train the ML model

```bash
python train_model.py
```

**What this does:**
- Loads `data/heart.csv` (UCI Heart Disease dataset, 297 rows)
- Augments with synthetic lifestyle/family features to match the full form
- Trains 3 models: Logistic Regression, Random Forest, XGBoost
- Picks best model by ROC-AUC score
- Saves `models/heart_model.pkl`
- Generates SHAP feature importance plot → `models/shap_*.png`

> 📥 **Dataset:** Download from [Kaggle — Heart Disease UCI](https://www.kaggle.com/datasets/ronitf/heart-disease-uci)
> Place the CSV as `data/heart.csv`. The script auto-generates synthetic data if not found.

---

### Step 3 — Start the API server

```bash
uvicorn api.main:app --reload --port 8000
```

You should see:
```
✅ Model loaded: XGBoost
INFO:     Uvicorn running on http://127.0.0.1:8000
```

---

### Step 4 — Open the frontend

Simply open in your browser:
```
heart_risk_project/frontend/index.html
```

Or serve it with a simple HTTP server:
```bash
cd frontend
python -m http.server 3000
# Visit: http://localhost:3000
```

---

## 🤖 AI Chatbot Setup

The AI Health Advisor chatbot uses Claude (Anthropic API).

1. Get your API key from [console.anthropic.com](https://console.anthropic.com)
2. In the app, click **"🔑 API Key"** in the top navigation
3. Paste your key (format: `sk-ant-api03-...`)
4. The chatbot will activate after you complete your risk assessment

**OR** set it server-side in `.env`:
```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/health` | Model status |
| POST | `/predict` | Heart risk prediction |
| POST | `/chat` | AI chatbot (needs API key) |
| POST | `/upload-report` | PDF/image field extraction |

### Example `/predict` request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 55, "sex": 1, "cp": 2, "trestbps": 145,
    "chol": 260, "fbs": 0, "restecg": 0, "thalach": 150,
    "exang": 1, "oldpeak": 2.0, "slope": 1, "ca": 1, "thal": 2,
    "bmi": 28.5, "smoking_score": 2, "alcohol_score": 1,
    "activity_score": 1, "sleep_score": 2, "stress_level": 7,
    "diet_score": 4, "family_hx": 1, "hypertension": 1,
    "diabetes": 0, "prev_heart_disease": 0, "high_cholesterol": 1,
    "anxiety_depression": 0, "symptom_chest_pain": 1,
    "symptom_shortness_breath": 0, "symptom_dizziness": 0,
    "symptom_fatigue": 1
  }'
```

### Example response:
```json
{
  "prediction": 1,
  "probability": 0.7823,
  "risk_level": "High",
  "risk_score": 78,
  "model_name": "XGBoost",
  "message": "High risk detected. Please schedule a cardiology consultation soon.",
  "top_factors": [
    {"label": "Chest Pain Type", "shap_value": 0.234, "direction": "increases"},
    {"label": "Max Heart Rate", "shap_value": 0.187, "direction": "decreases"},
    ...
  ],
  "recommendations": [
    {"title": "Quit Smoking", "text": "...", "urgency": "urgent"},
    ...
  ]
}
```

---

## 🧠 Model Details

| Model | Features Used | CV ROC-AUC |
|-------|--------------|------------|
| Logistic Regression | 30 features | ~0.85 |
| Random Forest | 30 features | ~0.89 |
| **XGBoost** (typically best) | 30 features | **~0.91** |

### Feature Categories:

**Core UCI (13):** age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, ECG, max heart rate, exercise angina, ST depression, ST slope, major vessels, thalassemia

**Extended Lifestyle (17):** BMI, smoking score, alcohol, activity level, sleep quality, stress level, diet risk score, family history, hypertension, diabetes, previous heart disease, high cholesterol, anxiety/depression, 4 symptom flags

### SHAP Explainability:
Every prediction includes SHAP values showing exactly which factors increased or decreased risk and by how much.

---

## 📋 Input Form Features

The 6-page assessment collects:

1. **Personal Profile** — Name, age, gender, height/weight (auto-BMI), activity, smoking, alcohol, sleep, stress
2. **Diet & Symptoms** — Diet type, specific foods (risky vs healthy), 8 symptom cards, mental health
3. **Medical History** — 13 diagnoses, vitals (BP, cholesterol, heart rate, ECG details), medications
4. **Family History** — Dynamic family member cards, hereditary conditions
5. **Medical Reports** — PDF/image upload with field extraction
6. **Results** — Risk score gauge, radar chart, bar chart, SHAP chart, personalised recommendations, AI chatbot

---

## 🛠️ VS Code Development

1. Install recommended extensions:
   - Python, Pylance
   - REST Client (for API testing)
   - Live Server (for frontend)

2. Run in VS Code terminal:
```bash
# Terminal 1 — API
uvicorn api.main:app --reload --port 8000

# Terminal 2 — Frontend (optional)
cd frontend && python -m http.server 3000
```

3. Open `http://localhost:3000` or directly open `frontend/index.html`

---

## 🔒 Privacy

- No data is stored on any server
- All ML processing happens locally on your machine  
- Chat history is in-memory only, cleared on page refresh
- Your API key is stored in browser memory only (not saved anywhere)

---

## 📦 Dependencies

```
pandas, numpy, scikit-learn, xgboost, shap     ← ML
fastapi, uvicorn, pydantic, python-multipart    ← API
pdfplumber                                      ← PDF extraction
anthropic                                       ← AI chatbot
matplotlib, seaborn                             ← Plotting
python-dotenv                                   ← Config
```

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `Model not found` | Run `python train_model.py` first |
| `CORS error` | Make sure API is running on port 8000 |
| Chatbot not responding | Click 🔑 API Key and enter your Anthropic key |
| API returns 503 | Model not trained yet — run `python train_model.py` |
| heart.csv not found | Download from Kaggle or script auto-generates synthetic data |

---

## ⚕️ Medical Disclaimer

This application is for **informational and educational purposes only**. It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.
