import os
from flask import Flask, jsonify, request, render_template_string
import pandas as pd
from src.components.model_trainer import FEATURES
from src.utils.serialization import load_model

app = Flask(__name__)
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/home_loan_pipeline.joblib")

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Home Loan Approval Predictor</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; padding: 32px 16px; background: #f3f6fb; color: #172033; font-family: Arial, sans-serif; }
    .container { max-width: 900px; margin: auto; }
    header { margin-bottom: 24px; }
    h1 { margin-bottom: 8px; color: #123b70; }
    .subtitle, .note { color: #526176; line-height: 1.5; }
    form, .result, .status { background: white; border-radius: 14px; padding: 24px; box-shadow: 0 5px 22px #15294a12; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 18px; }
    label { display: block; font-weight: 600; margin-bottom: 7px; }
    input, select { width: 100%; padding: 11px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 15px; background: white; }
    input:focus, select:focus { outline: 2px solid #93c5fd; border-color: #2563eb; }
    button { margin-top: 22px; padding: 13px 22px; background: #1558a6; border: 0; border-radius: 8px; color: white; font-size: 16px; font-weight: 700; cursor: pointer; }
    button:hover { background: #0d4384; }
    .result { margin-top: 20px; border-left: 5px solid #1558a6; }
    .approved { border-left-color: #16834a; } .rejected { border-left-color: #b45309; }
    .error { color: #b42318; font-weight: 600; }
    .status { margin-bottom: 18px; font-size: 14px; }
    @media (max-width: 520px) { body { padding: 18px 10px; } form, .result { padding: 18px; } }
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>Home Loan Approval Predictor</h1>
    <p class="subtitle">Enter applicant information to test the trained machine-learning model.</p>
  </header>
  <div class="status">
    {% if model_available %}Model artifact found. Ready for predictions.{% else %}<span class="error">Model not trained yet.</span> Run <code>python -m src.pipeline.train_pipeline</code> after placing the Kaggle training CSV in <code>data/raw/train.csv</code>.{% endif %}
  </div>
  <form method="post" action="/predict">
    <div class="grid">
      <div><label for="Gender">Gender</label><select id="Gender" name="Gender" required><option>Male</option><option>Female</option></select></div>
      <div><label for="Married">Married</label><select id="Married" name="Married" required><option>Yes</option><option>No</option></select></div>
      <div><label for="Dependents">Dependents</label><select id="Dependents" name="Dependents" required><option>0</option><option>1</option><option>2</option><option>3+</option></select></div>
      <div><label for="Education">Education</label><select id="Education" name="Education" required><option>Graduate</option><option>Not Graduate</option></select></div>
      <div><label for="Self_Employed">Self employed</label><select id="Self_Employed" name="Self_Employed" required><option>No</option><option>Yes</option></select></div>
      <div><label for="ApplicantIncome">Applicant monthly income</label><input id="ApplicantIncome" name="ApplicantIncome" type="number" min="0" step="any" value="5000" required></div>
      <div><label for="CoapplicantIncome">Co-applicant monthly income</label><input id="CoapplicantIncome" name="CoapplicantIncome" type="number" min="0" step="any" value="1500" required></div>
      <div><label for="LoanAmount">Loan amount (dataset units)</label><input id="LoanAmount" name="LoanAmount" type="number" min="0" step="any" value="120" required></div>
      <div><label for="Loan_Amount_Term">Loan term (months)</label><input id="Loan_Amount_Term" name="Loan_Amount_Term" type="number" min="1" step="1" value="360" required></div>
      <div><label for="Credit_History">Credit history</label><select id="Credit_History" name="Credit_History" required><option value="1">Meets dataset criterion (1)</option><option value="0">Does not meet criterion (0)</option></select></div>
      <div><label for="Property_Area">Property area</label><select id="Property_Area" name="Property_Area" required><option>Urban</option><option>Semiurban</option><option>Rural</option></select></div>
    </div>
    <button type="submit">Predict loan outcome</button>
  </form>
  {% if result %}
  <section class="result {{ 'approved' if result.prediction == 'Y' else 'rejected' }}">
    <h2>Model prediction: {{ 'Likely approved' if result.prediction == 'Y' else 'Likely not approved' }}</h2>
    <p>Estimated model probability for the approved class: <strong>{{ '%.1f'|format(result.probability * 100) }}%</strong></p>
  </section>
  {% endif %}
  {% if error %}<section class="result"><p class="error">{{ error }}</p></section>{% endif %}
  <p class="note">Educational demonstration only. This prediction is not a lending decision, credit assessment, or guarantee of an actual lender's outcome.</p>
</div>
</body>
</html>
"""

@app.get("/")
def index():
    return render_template_string(PAGE, model_available=os.path.exists(MODEL_PATH), result=None, error=None)

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_available": os.path.exists(MODEL_PATH)})

@app.route("/predict", methods=["POST"])
def predict():
    if not os.path.exists(MODEL_PATH):
        message = "Model not found. Download the Kaggle train.csv to data/raw/train.csv and run python -m src.pipeline.train_pipeline."
        if request.is_json:
            return jsonify({"error": message}), 503
        return render_template_string(PAGE, model_available=False, result=None, error=message), 503

    payload = request.get_json(silent=True) if request.is_json else request.form.to_dict()
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object or submit the web form."}), 400
    missing = [name for name in FEATURES if name not in payload or payload[name] == ""]
    if missing:
        message = f"Missing required fields: {', '.join(missing)}"
        if request.is_json:
            return jsonify({"error": message}), 400
        return render_template_string(PAGE, model_available=True, result=None, error=message), 400
    try:
        row = pd.DataFrame([{name: payload[name] for name in FEATURES}], columns=FEATURES)
        for column in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]:
            row[column] = pd.to_numeric(row[column], errors="raise")
        model = load_model(MODEL_PATH)
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])
        result = {"prediction": "Y" if prediction == 1 else "N", "probability": probability}
        if request.is_json:
            return jsonify({
                "prediction": result["prediction"],
                "class_probability_approved": probability,
                "disclaimer": "Educational model output only; not a credit decision.",
            })
        return render_template_string(PAGE, model_available=True, result=result, error=None)
    except (ValueError, TypeError) as exc:
        message = f"Invalid input: {exc}"
        if request.is_json:
            return jsonify({"error": message}), 400
        return render_template_string(PAGE, model_available=True, result=None, error=message), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
