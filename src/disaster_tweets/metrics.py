"""Evaluation metrics shared by all three models.

Kaggle scores this competition with F1 of the positive class (label 1):
precision and recall are computed from TP, FP and FN with 1 as the positive
label (Kaggle competition page, Evaluation tab). In scikit-learn this is
average="binary", the same setting as compute_metrics in the course
many-to-one (BERT on IMDB) notebook.
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_scores(y_true, y_pred) -> dict[str, float]:
    """F1, precision and recall of class 1, plus accuracy for reference."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        np.asarray(y_true), np.asarray(y_pred), average="binary", pos_label=1, zero_division=0
    )
    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
