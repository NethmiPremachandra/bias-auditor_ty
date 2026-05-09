"""
Model training and evaluation utilities for the bias-auditor pipeline.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


def train_logistic(X_train, y_train):
    """Train a Logistic Regression classifier with balanced class weights.

    Args:
        X_train: Feature matrix (array-like or pd.DataFrame).
        y_train: Binary target Series or array.

    Returns:
        Fitted LogisticRegression instance.
    """
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    print(
        f"[train] Logistic Regression fitted  "
        f"({X_train.shape[0]:,} rows, {X_train.shape[1]} features)."
    )
    return model


def train_xgboost(X_train, y_train):
    """Train an XGBoost gradient-boosted classifier.

    Uses logloss as the evaluation metric and a fixed depth to limit
    overfitting on the relatively small COMPAS dataset.

    Args:
        X_train: Feature matrix (array-like or pd.DataFrame).
        y_train: Binary target Series or array.

    Returns:
        Fitted XGBClassifier instance.
    """
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)
    print(
        f"[train] XGBoost fitted              "
        f"({X_train.shape[0]:,} rows, {X_train.shape[1]} features)."
    )
    return model


def evaluate_model(model, X_test, y_test, model_name):
    """Compute and print overall binary classification metrics.

    Args:
        model:      Fitted sklearn-compatible classifier.
        X_test:     Test feature matrix.
        y_test:     True binary labels.
        model_name: Label used in printed output and returned dict.

    Returns:
        dict with keys: model, accuracy, precision, recall, f1, roc_auc.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model":     model_name,
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    print(f"\n[evaluate] {model_name}")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k:<12}: {v}")

    return metrics


def evaluate_by_group(model, X_test, y_test, sensitive, model_name):
    """Evaluate model performance broken down by each demographic group.

    Computes accuracy, false positive rate (FPR = FP / N_actual_negative),
    and false negative rate (FNR = FN / N_actual_positive) for every unique
    value in the sensitive attribute. These metrics directly expose the two
    error asymmetries that matter most in high-stakes classification.

    Args:
        model:      Fitted sklearn-compatible classifier.
        X_test:     Test feature matrix.
        y_test:     True binary labels (array-like).
        sensitive:  Protected attribute Series aligned with X_test index.
        model_name: Label used in printed output and returned dataframe.

    Returns:
        pd.DataFrame with columns: model, group, n, accuracy, fpr, fnr.
    """
    y_pred = model.predict(X_test)
    y_true = np.asarray(y_test)
    sens   = np.asarray(sensitive)

    rows = []
    for group in sorted(np.unique(sens)):
        mask = sens == group
        yt = y_true[mask]
        yp = y_pred[mask]

        if len(yt) == 0:
            continue

        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        acc = round((tp + tn) / len(yt), 4)
        fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
        fnr = round(fn / (fn + tp), 4) if (fn + tp) > 0 else 0.0

        rows.append({
            "model":    model_name,
            "group":    group,
            "n":        int(len(yt)),
            "accuracy": acc,
            "fpr":      fpr,
            "fnr":      fnr,
        })

    df = pd.DataFrame(rows)

    col_widths = {"group": 20, "n": 6, "accuracy": 10, "fpr": 8, "fnr": 8}
    header = (
        f"  {'group':<20} {'n':>6} {'accuracy':>10} {'fpr':>8} {'fnr':>8}"
    )
    print(f"\n[evaluate_by_group] {model_name}")
    print(header)
    print("  " + "-" * 56)
    for _, row in df.iterrows():
        print(
            f"  {row['group']:<20} {row['n']:>6} "
            f"{row['accuracy']:>10} {row['fpr']:>8} {row['fnr']:>8}"
        )

    return df


def save_model(model, path):
    """Serialize a fitted model to disk using joblib.

    Args:
        model: Fitted sklearn-compatible model object.
        path:  Destination file path (str or Path-like). Should end in .pkl.
    """
    joblib.dump(model, path)
    print(f"[train] Model saved -> {path}")
