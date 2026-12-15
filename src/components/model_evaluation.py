from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from src.components.model_trainer import FEATURES

def evaluate_model(model, test_df):
    x_test = test_df[FEATURES]
    y_true = test_df["Loan_Status"].map({"N": 0, "Y": 1})
    y_pred = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if len(set(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, model.predict_proba(x_test)[:, 1]))
    return metrics
