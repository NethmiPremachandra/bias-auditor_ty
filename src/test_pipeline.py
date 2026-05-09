"""
Smoke test for the ingest → preprocess pipeline.

Run from the project root:
    python src/test_pipeline.py
"""

from pathlib import Path
from ingest import load_compas, load_adult, validate_dataset
from preprocess import preprocess_compas, preprocess_adult, split_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"

# ── Load ───────────────────────────────────────────────────────────────
compas = load_compas(RAW / "compas-scores-two-years.csv")
adult  = load_adult(RAW / "adult.data")

# ── Validate ───────────────────────────────────────────────────────────
validate_dataset(compas, "COMPAS")
validate_dataset(adult,  "UCI Adult Income")

# ── Preprocess ────────────────────────────────────────────────────────
X_c, y_c, sens_c = preprocess_compas(compas)
X_a, y_a, sens_a = preprocess_adult(adult)

# ── Split ─────────────────────────────────────────────────────────────
X_c_tr, X_c_te, y_c_tr, y_c_te, s_c_tr, s_c_te = split_data(X_c, y_c, sens_c)
X_a_tr, X_a_te, y_a_tr, y_a_te, s_a_tr, s_a_te = split_data(X_a, y_a, sens_a)

# ── Shape report ──────────────────────────────────────────────────────
print("\n-- Shape report ---------------------------------------------")
print(f"  COMPAS  X_train : {X_c_tr.shape}")
print(f"  COMPAS  X_test  : {X_c_te.shape}")
print(f"  COMPAS  y_train : {y_c_tr.shape}")
print(f"  COMPAS  y_test  : {y_c_te.shape}")
print(f"  COMPAS  sens_tr : {s_c_tr.shape}")
print(f"  COMPAS  sens_te : {s_c_te.shape}")
print()
print(f"  Adult   X_train : {X_a_tr.shape}")
print(f"  Adult   X_test  : {X_a_te.shape}")
print(f"  Adult   y_train : {y_a_tr.shape}")
print(f"  Adult   y_test  : {y_a_te.shape}")
print(f"  Adult   sens_tr : {s_a_tr.shape}")
print(f"  Adult   sens_te : {s_a_te.shape}")
print("\nAll checks passed.")
