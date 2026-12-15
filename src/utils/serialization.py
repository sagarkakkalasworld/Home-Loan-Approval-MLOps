from pathlib import Path
import joblib

def save_model(model, path: str = "artifacts/home_loan_pipeline.joblib") -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return str(output)

def load_model(path: str = "artifacts/home_loan_pipeline.joblib"):
    return joblib.load(path)
