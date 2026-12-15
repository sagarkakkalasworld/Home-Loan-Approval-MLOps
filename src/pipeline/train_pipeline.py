import json
import os
from pathlib import Path
import yaml
from src.components.data_ingestion import ingest_data
from src.components.data_validation import validate_dataframe
from src.components.model_trainer import train_model
from src.components.model_evaluation import evaluate_model
from src.utils.serialization import save_model
from src.logger.logging_config import get_logger

logger = get_logger(__name__)

def run_training():
    with open("config/model.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    train_df, test_df = ingest_data(
        test_size=config["test_size"], random_state=config["random_state"]
    )
    validate_dataframe(train_df)
    validate_dataframe(test_df)
    model = train_model(
        train_df,
        random_state=config["random_state"],
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
    )
    metrics = evaluate_model(model, test_df)
    model_path = save_model(model, os.getenv("MODEL_PATH", "artifacts/home_loan_pipeline.joblib"))
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved model to %s; metrics=%s", model_path, metrics)
    return metrics

if __name__ == "__main__":
    run_training()
