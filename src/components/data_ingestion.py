from pathlib import Path
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger.logging_config import get_logger

logger = get_logger(__name__)

def ingest_data(path: str | None = None, test_size: float = 0.2, random_state: int = 42):
    csv_path = Path(path or os.getenv("DATA_PATH", "data/raw/train.csv"))
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}. Download the Kaggle train.csv and place it at data/raw/train.csv.")
    df = pd.read_csv(csv_path)
    if "Loan_Status" not in df.columns:
        raise ValueError("Expected target column 'Loan_Status' in training CSV.")
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["Loan_Status"]
    )
    logger.info("Loaded %d rows; train=%d test=%d", len(df), len(train_df), len(test_df))
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
