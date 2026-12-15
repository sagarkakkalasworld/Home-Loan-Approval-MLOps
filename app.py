import os
from flask import Flask, jsonify, request, render_template_string
import pandas as pd
from src.components.model_trainer import FEATURES
from src.utils.serialization import load_model

app = Flask(__name__)
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/home_loan_pipeline.joblib")

FORM = """<!doctype html><html><head><title>Home Loan Demo</title></head><body>
<h1>Home Loan Approval Prediction (Educational Demo)</h1>
<p>Not for real lending decisions. Submit applicant attributes as JSON to POST /predict.</p>
<p>API health: <a href="/health">/health</a></p></body></html>"""

@app.get("/")
def index():
    return render_template_string(FORM)

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_available": os.path.exists(MODEL_PATH)})

@app.post("/predict")
def predict():
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not found. Run python -m src.pipeline.train_pipeline first."}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object."}), 400
    missing = [name for name in FEATURES if name not in payload]
    if missing:
        return jsonify({"error": "Missing required features.", "missing": missing}), 400
    try:
        model = load_model(MODEL_PATH)
        row = pd.DataFrame([{name: payload[name] for name in FEATURES}], columns=FEATURES)
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])
        return jsonify({
            "prediction": "Y" if prediction == 1 else "N",
            "class_probability_approved": probability,
            "disclaimer": "Educational model output only; not a credit decision or financial advice.",
        })
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
