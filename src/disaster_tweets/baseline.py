"""Classical baseline: TF-IDF features + Logistic Regression (scikit-learn).

TF-IDF settings follow the scikit-learn documentation (TfidfVectorizer), which is
outside the course material. Logistic regression models the probability of class 1
as a logistic sigmoid of a linear function of the features and is trained by
minimising the cross-entropy error (Bishop, section 4.3.2). The C parameter is the
inverse strength of the L2 penalty (lecture 2, slide 37).
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .metrics import classification_scores


def make_baseline(C: float = 1.0, class_weight: str | None = None) -> Pipeline:
    """TF-IDF on word unigrams and bigrams, then L2-regularised logistic regression.

    token_pattern=r"\\S+" splits on spaces, the same tokenisation as the sequence model,
    because the texts are already cleaned by clean_text.
    min_df=2 keeps n-grams that appear in at least 2 tweets, like the vocabulary rule.
    sublinear_tf=True uses 1 + log(count), so a word repeated in one tweet is not over-weighted.
    class_weight="balanced" weights each class inversely to its frequency, so errors on the
    smaller class (disasters) cost more (lecture 2, slide 48).
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("logreg", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000)),
    ])


def cross_validate_baseline(texts: list[str], labels, folds, C: float, class_weight: str | None = None) -> list[float]:
    """F1 of class 1 on each validation fold, for one value of C."""
    texts = np.asarray(texts, dtype=object)
    labels = np.asarray(labels)
    fold_f1 = []
    for train_positions, val_positions in folds:
        model = make_baseline(C, class_weight)
        model.fit(texts[train_positions], labels[train_positions])
        predictions = model.predict(texts[val_positions])
        fold_f1.append(classification_scores(labels[val_positions], predictions)["f1"])
    return fold_f1


def tune_C(texts: list[str], labels, folds, C_values: list[float], class_weight: str | None = None) -> pd.DataFrame:
    """Cross-validated F1 for each C. One row per C with the mean, the std and the fold scores."""
    rows = []
    for C in C_values:
        fold_f1 = cross_validate_baseline(texts, labels, folds, C, class_weight)
        rows.append({"C": C, "mean_f1": np.mean(fold_f1), "std_f1": np.std(fold_f1), "fold_f1": fold_f1})
    return pd.DataFrame(rows)
