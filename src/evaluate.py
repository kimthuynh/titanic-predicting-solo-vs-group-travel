import numpy as np
from typing import Dict
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
)

def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }

    # ROC-AUC requires both classes present
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["roc_auc"] = float("nan")

    cm = confusion_matrix(y_true, y_pred)
    out["tn"] = float(cm[0, 0])
    out["fp"] = float(cm[0, 1])
    out["fn"] = float(cm[1, 0])
    out["tp"] = float(cm[1, 1])
    return out
