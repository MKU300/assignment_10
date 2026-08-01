# ❤️ Heart Disease Prediction — ML Deployment Project
Name : Manthan Ugale
Reg NO: 23BAI10515
Application Number :IN26009794

> A production-ready machine learning application that predicts cardiovascular disease risk from clinical parameters, deployed as a REST API using Flask on Render.

---

## 🔗 Live Deployment

**Deployed URL:** `https://assignment-10-d4l3.onrender.com`

> ⚠️ Replace the URL above with your actual Render deployment link after deploying.

---

## 📋 Project Overview

| Item           | Detail                            |
|----------------|-----------------------------------|
| Dataset        | UCI Heart Disease (303 records)   |
| Algorithm      | Random Forest Classifier          |
| Accuracy       | 85.25%                            |
| Framework      | Flask 3.0                         |
| Deployment     | Render (Free Tier)                |
| Model Format   | Joblib `.pkl`                     |

---

## 📁 Repository Structure

```
HeartDiseaseDeployment/
│
├── app.py                 # Flask REST API
├── train_model.py         # Data preprocessing + model training
├── model.pkl              # Trained Random Forest model (Joblib)
├── feature_names.pkl      # Feature order for inference
├── heart.csv              # Dataset
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
│
├── templates/
│   └── index.html         # Optional web UI
│
└── static/                # Static assets (optional)
```

---

## 🧪 Task 1: Data Understanding & Preprocessing

### Dataset Features

| Feature    | Type       | Description                                         |
|------------|------------|-----------------------------------------------------|
| `age`      | Numerical  | Age in years                                        |
| `sex`      | Binary     | 1 = Male, 0 = Female                                |
| `cp`       | Categorical| Chest pain type (0–3)                               |
| `trestbps` | Numerical  | Resting blood pressure (mm Hg)                      |
| `chol`     | Numerical  | Serum cholesterol (mg/dl)                           |
| `fbs`      | Binary     | Fasting blood sugar > 120 mg/dl (1 = true)          |
| `restecg`  | Categorical| Resting ECG results (0–2)                           |
| `thalach`  | Numerical  | Maximum heart rate achieved                          |
| `exang`    | Binary     | Exercise induced angina (1 = yes)                   |
| `oldpeak`  | Numerical  | ST depression induced by exercise                   |
| `slope`    | Categorical| Slope of peak exercise ST segment (0–2)             |
| `ca`       | Numerical  | Number of major vessels coloured (0–3)              |
| `thal`     | Categorical| Thalassemia type (0–3)                              |
| `target`   | **Target** | 1 = Heart Disease, 0 = No Heart Disease             |

**Preprocessing steps:**
- No missing values found in the dataset
- 80/20 train-test split with stratification (242 train / 61 test)

---

## 🤖 Task 2: Model Development

**Algorithm:** Random Forest Classifier

```python
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
```

**Evaluation:**
- **Accuracy Score: 85.25%**
- Saved using `joblib.dump(model, "model.pkl")`

Run training locally:
```bash
python train_model.py
```

---

## 🌐 Task 3: API Development

### Endpoints

| Method | Endpoint     | Description                      |
|--------|--------------|----------------------------------|
| GET    | `/`          | Web UI (optional HTML interface) |
| GET    | `/health`    | Health check for uptime          |
| GET    | `/features`  | List of expected input features  |
| POST   | `/predict`   | Get heart disease prediction     |

### Example Request

```bash
curl -X POST https://heartdisease-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
  }'
```

### Example Response

```json
{
  "prediction": "Heart Disease Detected",
  "confidence": 0.87,
  "risk_level": "High",
  "raw_prediction": 1
}
```

---

## ☁️ Task 4: Render Deployment Guide

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Heart Disease Prediction API"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/HeartDiseaseDeployment.git
git push -u origin main
```

### Step 2 — Deploy on Render

1. Go to [render.com](https://render.com) → **New → Web Service**
2. Connect your GitHub repository
3. Configure:

| Setting         | Value                            |
|-----------------|----------------------------------|
| **Environment** | Python 3                         |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `gunicorn app:app`              |
| **Plan**        | Free                             |

4. Click **Deploy Web Service**
5. Copy the generated URL and update this README

> 💡 **Free tier note:** The Render free tier spins down after 15 minutes of inactivity. The first request after sleep may take ~30 seconds to wake up.

---

## 🖥️ Run Locally

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/HeartDiseaseDeployment.git
cd HeartDiseaseDeployment

# Install dependencies
pip install -r requirements.txt

# Train the model (generates model.pkl)
python train_model.py

# Start Flask server
python app.py
# Visit: http://localhost:5000
```

---

## 📝 Task 5: Conclusion

The Random Forest Classifier achieved an accuracy of **85.25%** on the UCI Heart Disease dataset, demonstrating strong performance for this binary classification task. The model effectively learned patterns from 13 clinical features including age, cholesterol levels, chest pain type, and ECG results to identify patients at cardiovascular risk.

**Deployment challenges** included managing environment compatibility between local scikit-learn and Render's runtime, handling cold starts on Render's free tier, and ensuring proper input validation for the REST API to gracefully handle malformed requests.

This project highlights the critical role of **MLOps** in modern machine learning. A model that achieves high accuracy in isolation provides little business value without reliable deployment infrastructure. MLOps bridges the gap between experimentation and production by integrating version control, automated training pipelines, containerized deployment, and continuous monitoring — ensuring ML models remain accurate, maintainable, and scalable in real-world environments.

---

## 👨‍💻 Author

**Manthan** — B.Tech AI/ML, VIT Bhopal University  
GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
