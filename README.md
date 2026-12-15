# Home Loan Approval MLOps

An educational end-to-end MLOps project using the classic Kaggle Loan Prediction dataset. It demonstrates modular data ingestion, validation, preprocessing, model training/evaluation, model persistence, and a Flask prediction API.

> **Responsible-use notice:** This project is for learning only. Do not use its predictions to approve or reject real loan applicants. The small historical dataset may contain bias and is not evidence of fairness, legal compliance, or creditworthiness.

## Dataset

Download the **Loan Prediction Problem Dataset** from [Kaggle](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset). Put the labeled `train.csv` at `data/raw/train.csv`. The target column is `Loan_Status` (Y/N). Dataset files are not committed; follow Kaggle's terms.

Expected predictors: Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
mkdir -p data/raw
# Copy Kaggle train.csv into data/raw/train.csv
python -m src.pipeline.train_pipeline
python app.py
```

Open http://127.0.0.1:5000. API: `GET /health`, `POST /predict`.

Example request:

```bash
curl -X POST http://127.0.0.1:5000/predict -H 'Content-Type: application/json' -d '{"Gender":"Male","Married":"Yes","Dependents":"1","Education":"Graduate","Self_Employed":"No","ApplicantIncome":5000,"CoapplicantIncome":1500,"LoanAmount":120,"Loan_Amount_Term":360,"Credit_History":1,"Property_Area":"Urban"}'
```

## Pipeline

1. Load CSV and split labeled data reproducibly.
2. Validate required columns and target values.
3. Impute missing values, scale numeric columns, one-hot encode categorical columns.
4. Train a Random Forest baseline.
5. Evaluate with accuracy, precision, recall, F1, ROC-AUC (when defined), and confusion matrix.
6. Persist the complete preprocessing/model pipeline and metrics under `artifacts/`.
7. Serve predictions with Flask.

## Structure

```text
config/                 schema and model configuration
data/raw/               local Kaggle CSV (ignored by git)
notebook/               EDA and experimentation
src/components/         ingestion, validation, transformation, training, evaluation
src/pipeline/           training orchestration
src/utils/              serialization helpers
src/logger/             logging setup
src/exception/          custom exception
tests/                  unit tests
app.py                  Flask prediction API
Dockerfile              container image
.github/workflows/      CI workflow
```

## Tests

```bash
pytest -q
```

## Docker

Train a model first, then:

```bash
docker build -t home-loan-approval-mlops .
docker run --rm -p 5000:5000 -v "$(pwd)/artifacts:/app/artifacts" home-loan-approval-mlops
```

## Next extensions

Add MLflow experiment tracking, DVC data versioning, data/drift monitoring, model registry approval gates, and deployment to AWS (ECR plus EC2/ECS). MongoDB ingestion can be added as an alternative source in a later milestone.
