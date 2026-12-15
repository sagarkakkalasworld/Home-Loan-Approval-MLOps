from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from src.components.data_transformation import build_preprocessor

FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
    "Credit_History", "Property_Area",
]

def train_model(train_df, random_state: int = 42, n_estimators: int = 300, max_depth: int = 8):
    x_train = train_df[FEATURES]
    y_train = train_df["Loan_Status"].map({"N": 0, "Y": 1})
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            class_weight="balanced", random_state=random_state,
        )),
    ])
    model.fit(x_train, y_train)
    return model
