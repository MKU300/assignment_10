# ============================================================
# app.py — Flask REST API for Heart Disease Prediction
# Task 3: API Development
# ============================================================

from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# ─── Load model and feature names on startup ─────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(__file__), "feature_names.pkl")

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)

print(f"✓ Model loaded from: {MODEL_PATH}")
print(f"✓ Features expected: {feature_names}")


# ─── Route: Home page (optional UI) ──────────────────────────
@app.route("/")
def home():
    """Serve the HTML prediction form (optional UI)."""
    return render_template("index.html")


# ─── Route: Health check ──────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for Render uptime monitoring."""
    return jsonify({"status": "ok", "message": "Heart Disease API is running"}), 200


# ─── Route: Predict (JSON API) ───────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts patient clinical data as JSON and returns prediction.

    Expected JSON body:
    {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
        "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
        "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
    }

    Returns:
    {
        "prediction": "Heart Disease Detected",
        "confidence": 0.87,
        "risk_level": "High"
    }
    """
    try:
        data = request.get_json(force=True)

        # Validate all required features are present
        missing_fields = [f for f in feature_names if f not in data]
        if missing_fields:
            return jsonify({
                "error": f"Missing fields: {missing_fields}",
                "required_fields": feature_names
            }), 400

        # Build input array in correct feature order
        input_values = [float(data[f]) for f in feature_names]
        input_array = np.array(input_values).reshape(1, -1)

        # Predict
        prediction = model.predict(input_array)[0]
        probabilities = model.predict_proba(input_array)[0]
        confidence = float(probabilities[int(prediction)])

        # Format result
        if prediction == 1:
            result = "Heart Disease Detected"
            risk_level = "High" if confidence >= 0.75 else "Moderate"
        else:
            result = "No Heart Disease Detected"
            risk_level = "Low" if confidence >= 0.75 else "Moderate"

        return jsonify({
            "prediction": result,
            "confidence": round(confidence, 4),
            "risk_level": risk_level,
            "raw_prediction": int(prediction)
        }), 200

    except ValueError as ve:
        return jsonify({"error": f"Invalid value: {str(ve)}"}), 422
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ─── Route: Feature info ──────────────────────────────────────
@app.route("/features", methods=["GET"])
def features():
    """Returns expected input features and their descriptions."""
    feature_info = {
        "age":      "Age of patient (years)",
        "sex":      "Sex (1 = male, 0 = female)",
        "cp":       "Chest pain type (0–3)",
        "trestbps": "Resting blood pressure (mm Hg)",
        "chol":     "Serum cholesterol (mg/dl)",
        "fbs":      "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
        "restecg":  "Resting ECG results (0–2)",
        "thalach":  "Maximum heart rate achieved",
        "exang":    "Exercise induced angina (1 = yes, 0 = no)",
        "oldpeak":  "ST depression induced by exercise",
        "slope":    "Slope of peak exercise ST segment (0–2)",
        "ca":       "Number of major vessels coloured by fluoroscopy (0–3)",
        "thal":     "Thalassemia (0 = normal, 1 = fixed defect, 2 = reversible defect, 3 = unknown)"
    }
    return jsonify({
        "features": feature_names,
        "descriptions": feature_info,
        "total_features": len(feature_names)
    }), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
