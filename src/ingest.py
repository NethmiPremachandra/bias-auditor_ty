"""
Data ingestion utilities for the bias-auditor pipeline.
"""

import pandas as pd
from pathlib import Path

COMPAS_KEEP_COLS = [
    "id", "name", "race", "sex", "age",
    "priors_count", "decile_score", "two_year_recid",
    "c_charge_degree",
]

ADULT_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]


def load_compas(path):
    """Load and clean the ProPublica COMPAS recidivism dataset.

    Keeps a fixed subset of columns relevant to fairness analysis, strips
    leading/trailing whitespace from all string columns, and returns the
    result as a tidy DataFrame.

    Args:
        path: Path-like or str pointing to compas-scores-two-years.csv.

    Returns:
        pd.DataFrame with columns: id, name, race, sex, age, priors_count,
        decile_score, two_year_recid, c_charge_degree.
    """
    df = pd.read_csv(path)

    missing = [c for c in COMPAS_KEEP_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"COMPAS file is missing expected columns: {missing}")

    df = df[COMPAS_KEEP_COLS].copy()

    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    print(f"[ingest] COMPAS loaded: {df.shape[0]:,} rows, {df.shape[1]} columns.")
    return df


def load_adult(path):
    """Load and clean the UCI Adult Income dataset.

    Reads the headerless .data file, assigns column names, strips whitespace,
    marks '?' entries as NaN, and converts the income column to a binary
    integer (income_binary: 1 = >50K, 0 = <=50K).

    Args:
        path: Path-like or str pointing to adult.data.

    Returns:
        pd.DataFrame with all original columns plus income_binary.
    """
    df = pd.read_csv(
        path,
        header=None,
        names=ADULT_COLS,
        na_values="?",
        skipinitialspace=True,
    )

    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    df["income_binary"] = (df["income"] == ">50K").astype(int)

    print(f"[ingest] Adult loaded: {df.shape[0]:,} rows, {df.shape[1]} columns.")
    return df


def validate_dataset(df, name):
    """Print a summary of a loaded dataset and confirm sensitive columns exist.

    Checks for the presence of 'race' and 'sex' columns, which are required
    for all downstream fairness computations.

    Args:
        df:   The DataFrame to validate.
        name: Human-readable label used in printed output.
    """
    n_missing = df.isnull().sum().sum()
    sensitive_present = [c for c in ("race", "sex") if c in df.columns]
    sensitive_absent  = [c for c in ("race", "sex") if c not in df.columns]

    print(f"\n-- {name} ----------------------------------")
    print(f"  Rows            : {df.shape[0]:,}")
    print(f"  Columns         : {df.shape[1]}")
    print(f"  Missing values  : {n_missing:,}")
    print(f"  Sensitive cols  : {sensitive_present} (ok)")
    if sensitive_absent:
        print(f"  WARNING — missing sensitive cols: {sensitive_absent}")
    print()
