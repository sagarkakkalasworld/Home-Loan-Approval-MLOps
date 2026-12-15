import pandas as pd
import pytest
from src.components.data_validation import validate_dataframe

def sample():
    return pd.DataFrame([{"Loan_ID":"LP001","Gender":"Male","Married":"Yes","Dependents":"0","Education":"Graduate","Self_Employed":"No","ApplicantIncome":5000,"CoapplicantIncome":0,"LoanAmount":120,"Loan_Amount_Term":360,"Credit_History":1,"Property_Area":"Urban","Loan_Status":"Y"}])

def test_valid_data_passes():
    validate_dataframe(sample())

def test_missing_column_fails():
    with pytest.raises(ValueError,match="missing required"):
        validate_dataframe(sample().drop(columns=["Loan_ID"]))

def test_invalid_target_fails():
    df=sample(); df.loc[0,"Loan_Status"]="maybe"
    with pytest.raises(ValueError,match="Unexpected"):
        validate_dataframe(df)
