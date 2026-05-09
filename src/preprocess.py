"""
Feature engineering and preprocessing for the bias-auditor pipeline.

Each preprocess_* function returns a (X, y, sensitive) triple:
  X         — feature matrix (pd.DataFrame)
  y         — target Series
  sensitive — original protected-attribute Series (race), preserved
              before one-hot encoding for use in fairness metrics
"""

import pandas as pd
from sklearn.model_selection import train_test_split

COMPAS_ENCODE_COLS = ["race", "sex", "c_charge_degree"]
COMPAS_DROP_COLS   = ["id", "name", "two_year_recid"]

ADULT_ENCODE_COLS  = ["workclass", "education", "marital_status",
                      "occupation", "relationship", "race", "sex"]
# income (string) is dropped to avoid leakage — income_binary is the target
ADULT_DROP_COLS    = ["fnlwgt", "native_country", "income", "income_binary"]


def _safe_col(name):
    """Replace characters rejected by XGBoost feature-name validation."""
    for ch in ("[", "]", "<", ">"):
        name = name.replace(ch, "_")
    return name


def preprocess_compas(df):
    """Prepare the COMPAS DataFrame for modelling.

    Drops identifier columns, preserves the raw race Series for fairness
    analysis, then one-hot encodes the categorical features.

    Args:
        df: Cleaned DataFrame produced by ingest.load_compas().

    Returns:
        X         (pd.DataFrame) : feature matrix
        y         (pd.Series)    : binary target (two_year_recid)
        sensitive (pd.Series)    : original race column (before encoding)
    """
    df = df.copy()

    sensitive = df["race"].copy()
    y = df["two_year_recid"].copy()

    df = df.drop(columns=COMPAS_DROP_COLS)

    missing_encode = [c for c in COMPAS_ENCODE_COLS if c not in df.columns]
    if missing_encode:
        raise ValueError(f"preprocess_compas: columns not found for encoding: {missing_encode}")

    X = pd.get_dummies(df, columns=COMPAS_ENCODE_COLS, drop_first=False)
    X.columns = [_safe_col(c) for c in X.columns]

    print(f"[preprocess] COMPAS -- X: {X.shape}, y: {y.shape}, sensitive: {sensitive.shape}")
    return X, y, sensitive


def preprocess_adult(df):
    """Prepare the UCI Adult DataFrame for modelling.

    Drops low-signal columns, preserves the raw race Series for fairness
    analysis, then one-hot encodes all remaining categorical features.
    The original income string column is also dropped after binarisation.

    Args:
        df: Cleaned DataFrame produced by ingest.load_adult().

    Returns:
        X         (pd.DataFrame) : feature matrix
        y         (pd.Series)    : binary target (income_binary)
        sensitive (pd.Series)    : original race column (before encoding)
    """
    df = df.copy()

    sensitive = df["race"].copy()
    y = df["income_binary"].copy()

    df = df.drop(columns=ADULT_DROP_COLS)

    present_encode = [c for c in ADULT_ENCODE_COLS if c in df.columns]

    X = pd.get_dummies(df, columns=present_encode, drop_first=False)
    X.columns = [_safe_col(c) for c in X.columns]

    print(f"[preprocess] Adult  -- X: {X.shape}, y: {y.shape}, sensitive: {sensitive.shape}")
    return X, y, sensitive


def split_data(X, y, sensitive, test_size=0.3, random_state=42):
    """Split features, target, and sensitive attribute into train/test sets.

    Uses stratification on y so class balance is preserved in both splits.
    The sensitive Series is sliced to match the same indices, keeping all
    three artefacts aligned for fairness metric computation.

    Args:
        X            (pd.DataFrame) : feature matrix
        y            (pd.Series)    : binary target
        sensitive    (pd.Series)    : protected attribute Series
        test_size    (float)        : fraction of data held out for testing
        random_state (int)          : random seed for reproducibility

    Returns:
        X_train, X_test, y_train, y_test, sens_train, sens_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    sens_train = sensitive.loc[X_train.index]
    sens_test  = sensitive.loc[X_test.index]

    print(
        f"[preprocess] split — train: {X_train.shape[0]:,} rows, "
        f"test: {X_test.shape[0]:,} rows  "
        f"(test_size={test_size}, seed={random_state})"
    )
    return X_train, X_test, y_train, y_test, sens_train, sens_test
