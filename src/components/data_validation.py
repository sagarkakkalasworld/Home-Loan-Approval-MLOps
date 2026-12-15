import pandas as pd

REQUIRED_COLUMNS = {
    "Loan_ID", "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
    "Credit_History", "Property_Area", "Loan_Status",
}

def validate_dataframe(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    invalid_targets = set(df["Loan_Status"].dropna().unique()) - {"Y", "N"}
    if invalid_targets:
        raise ValueError(f"Unexpected Loan_Status values: {sorted(invalid_targets)}")
    if df["Loan_Status"].isna().any():
        raise ValueError("Target Loan_Status contains missing values.")
