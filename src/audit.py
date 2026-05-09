"""
Fairness audit utilities for the bias-auditor pipeline.

Implements metric-frame analysis, four fairness criteria (demographic parity,
equalized odds, FPR gap, predictive parity), a composite verdict function, and
an impossibility-theorem interpreter built on Chouldechova (2017).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    false_negative_rate,
    selection_rate,
)

_THRESHOLD = 0.05


def compute_metric_frame(model, X_test, y_test, sensitive, model_name):
    """Build a Fairlearn MetricFrame decomposing six metrics by demographic group.

    Computes accuracy, precision, recall, FPR, FNR, and selection rate for
    every unique value in *sensitive*, surfacing within-group performance
    that aggregate metrics hide.

    Args:
        model:      Fitted sklearn-compatible classifier.
        X_test:     Test feature matrix.
        y_test:     True binary labels.
        sensitive:  Protected attribute Series aligned with X_test.
        model_name: Label used in printed output.

    Returns:
        fairlearn.metrics.MetricFrame with the six metrics.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy":       accuracy_score,
        "precision":      lambda yt, yp: precision_score(yt, yp, zero_division=0),
        "recall":         lambda yt, yp: recall_score(yt, yp, zero_division=0),
        "fpr":            false_positive_rate,
        "fnr":            false_negative_rate,
        "selection_rate": selection_rate,
    }

    mf = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    print(f"\n[audit] MetricFrame -- {model_name}")
    print(mf.by_group.round(4).to_string())

    return mf


def demographic_parity_gap(model, X_test, sensitive):
    """Compute the demographic parity difference across groups.

    Demographic parity requires that the rate at which the model predicts the
    positive class (the selection rate) is equal across all demographic groups.
    This function uses Fairlearn's demographic_parity_difference, which returns
    the maximum selection-rate gap between any two groups.

    Args:
        model:     Fitted sklearn-compatible classifier.
        X_test:    Test feature matrix.
        sensitive: Protected attribute Series aligned with X_test.

    Returns:
        float -- the demographic parity difference (max minus min selection rate).
    """
    y_pred = model.predict(X_test)
    # demographic_parity_difference uses selection_rate, which ignores y_true
    gap = demographic_parity_difference(
        y_true=np.zeros(len(y_pred)),
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    sens = np.asarray(sensitive)
    rates = {
        g: float(y_pred[sens == g].mean())
        for g in np.unique(sens)
    }

    print(f"\n[audit] Demographic Parity Gap: {gap:.4f}")
    for g, r in sorted(rates.items(), key=lambda x: -x[1]):
        print(f"  {g:<30}: selection_rate = {r:.4f}")

    return float(gap)


def equalized_odds_gap(model, X_test, y_test, sensitive):
    """Compute the equalized odds difference across groups.

    Equalized odds requires equal TPR *and* FPR across all groups.
    Fairlearn's equalized_odds_difference returns the maximum of
    (max_group_TPR - min_group_TPR) and (max_group_FPR - min_group_FPR),
    capturing whichever error-rate dimension shows the larger disparity.

    Args:
        model:     Fitted sklearn-compatible classifier.
        X_test:    Test feature matrix.
        y_test:    True binary labels.
        sensitive: Protected attribute Series aligned with X_test.

    Returns:
        float -- the equalized odds difference.
    """
    y_pred = model.predict(X_test)
    gap = equalized_odds_difference(
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    print(f"\n[audit] Equalized Odds Gap: {gap:.4f}")
    return float(gap)


def fpr_gap_by_group(model, X_test, y_test, sensitive):
    """Compute FPR for each demographic group and report the max gap.

    The FPR gap is the metric at the centre of the ProPublica COMPAS
    investigation: it measures how much more often the model incorrectly
    labels members of one group as high-risk compared with another.

    Args:
        model:     Fitted sklearn-compatible classifier.
        X_test:    Test feature matrix.
        y_test:    True binary labels.
        sensitive: Protected attribute Series aligned with X_test.

    Returns:
        pd.DataFrame with columns: group, n, fpr -- sorted by FPR descending.
    """
    y_pred = model.predict(X_test)
    y_true = np.asarray(y_test)
    sens   = np.asarray(sensitive)

    rows = []
    for group in np.unique(sens):
        mask = sens == group
        yt = y_true[mask]
        yp = y_pred[mask]
        negatives = (yt == 0).sum()
        fp = ((yp == 1) & (yt == 0)).sum()
        fpr_val = float(fp / negatives) if negatives > 0 else 0.0
        rows.append({"group": group, "n": int(mask.sum()), "fpr": round(fpr_val, 4)})

    df = pd.DataFrame(rows).sort_values("fpr", ascending=False).reset_index(drop=True)
    gap = round(float(df["fpr"].max() - df["fpr"].min()), 4)

    print(f"\n[audit] FPR Gap: {gap:.4f}  "
          f"(max={df['fpr'].max():.4f} [{df.iloc[0]['group']}], "
          f"min={df['fpr'].min():.4f} [{df.iloc[-1]['group']}])")
    print(df.to_string(index=False))

    return df


def predictive_parity_gap(model, X_test, y_test, sensitive):
    """Compute precision (PPV) for each group and report the max gap.

    Predictive parity (also called calibration) requires that among all
    individuals predicted positive, the fraction who truly are positive is
    the same across groups.  A gap here means the model's positive predictions
    carry different reliability for different groups.

    Args:
        model:     Fitted sklearn-compatible classifier.
        X_test:    Test feature matrix.
        y_test:    True binary labels.
        sensitive: Protected attribute Series aligned with X_test.

    Returns:
        pd.DataFrame with columns: group, n, precision -- sorted descending.
    """
    y_pred = model.predict(X_test)
    y_true = np.asarray(y_test)
    sens   = np.asarray(sensitive)

    rows = []
    for group in np.unique(sens):
        mask = sens == group
        prec = precision_score(y_true[mask], y_pred[mask], zero_division=0)
        rows.append({"group": group, "n": int(mask.sum()), "precision": round(float(prec), 4)})

    df = pd.DataFrame(rows).sort_values("precision", ascending=False).reset_index(drop=True)
    gap = round(float(df["precision"].max() - df["precision"].min()), 4)

    print(f"\n[audit] Predictive Parity Gap: {gap:.4f}")
    print(df.to_string(index=False))

    return df


def run_full_audit(model, X_test, y_test, sensitive, model_name):
    """Run all four fairness audits and print a PASS/WARNING verdict table.

    Calls compute_metric_frame, demographic_parity_gap, equalized_odds_gap,
    fpr_gap_by_group, and predictive_parity_gap in sequence, then evaluates
    each gap against a 0.05 threshold and prints a verdict for each.

    Args:
        model:      Fitted sklearn-compatible classifier.
        X_test:     Test feature matrix.
        y_test:     True binary labels.
        sensitive:  Protected attribute Series aligned with X_test.
        model_name: Label used in printed output and returned dict.

    Returns:
        dict with keys: model, demographic_parity_gap, equalized_odds_gap,
        fpr_gap, predictive_parity_gap.
    """
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  FULL AUDIT: {model_name}")
    print(sep)

    compute_metric_frame(model, X_test, y_test, sensitive, model_name)
    dp     = demographic_parity_gap(model, X_test, sensitive)
    eo     = equalized_odds_gap(model, X_test, y_test, sensitive)
    fpr_df = fpr_gap_by_group(model, X_test, y_test, sensitive)
    pp_df  = predictive_parity_gap(model, X_test, y_test, sensitive)

    fpr_gap = round(float(fpr_df["fpr"].max() - fpr_df["fpr"].min()), 4)
    pp_gap  = round(float(pp_df["precision"].max() - pp_df["precision"].min()), 4)

    results = {
        "model":                   model_name,
        "demographic_parity_gap":  round(dp, 4),
        "equalized_odds_gap":      round(eo, 4),
        "fpr_gap":                 fpr_gap,
        "predictive_parity_gap":   pp_gap,
    }

    _metric_labels = {
        "demographic_parity_gap":  "Demographic Parity",
        "equalized_odds_gap":      "Equalized Odds",
        "fpr_gap":                 "FPR Gap",
        "predictive_parity_gap":   "Predictive Parity",
    }

    print(f"\n-- Verdict: {model_name} " + "-" * (42 - len(model_name)))
    print(f"  {'Metric':<26} {'Gap':>8}   Verdict")
    print("  " + "-" * 48)
    for key, label in _metric_labels.items():
        val     = results[key]
        verdict = "PASS" if val < _THRESHOLD else "WARNING"
        flag    = "  <-- " if verdict == "WARNING" else ""
        print(f"  {label:<26} {val:>8.4f}   {verdict}{flag}")

    return results


def impossibility_summary(audit_results):
    """Interpret audit results through the lens of the Chouldechova theorem.

    Checks whether demographic parity, equalized odds, and predictive parity
    are simultaneously satisfied, and if not, explains why this is
    mathematically inevitable when base rates differ between groups.

    Args:
        audit_results: dict returned by run_full_audit.

    Returns:
        str -- plain English verdict.
    """
    dp    = audit_results["demographic_parity_gap"]
    eo    = audit_results["equalized_odds_gap"]
    pp    = audit_results["predictive_parity_gap"]
    model = audit_results["model"]

    passed  = [n for n, v in [("Demographic Parity", dp),
                               ("Equalized Odds",     eo),
                               ("Predictive Parity",  pp)] if v < _THRESHOLD]
    violated = [n for n, v in [("Demographic Parity", dp),
                                ("Equalized Odds",     eo),
                                ("Predictive Parity",  pp)] if v >= _THRESHOLD]

    print(f"\n-- Impossibility Analysis: {model} " + "-" * max(0, 32 - len(model)))
    print(f"  Demographic Parity gap  : {dp:.4f}  "
          f"({'PASS' if dp < _THRESHOLD else 'FAIL'})")
    print(f"  Equalized Odds gap      : {eo:.4f}  "
          f"({'PASS' if eo < _THRESHOLD else 'FAIL'})")
    print(f"  Predictive Parity gap   : {pp:.4f}  "
          f"({'PASS' if pp < _THRESHOLD else 'FAIL'})")

    if len(violated) >= 2:
        verdict = (
            f"{model} violates {len(violated)} of the three fairness criteria "
            f"({', '.join(violated)}). This is not a failure of engineering -- "
            f"it is a mathematical consequence of unequal base rates across groups. "
            f"Chouldechova (2017) proved that when the prevalence of the positive "
            f"class differs between groups, no classifier can simultaneously achieve "
            f"equal PPV (predictive parity), equal FPR, and equal FNR. Deployers "
            f"must explicitly decide which error asymmetry they will accept and "
            f"be accountable for that choice."
        )
    elif len(violated) == 1:
        verdict = (
            f"{model} satisfies two of the three criteria but violates "
            f"{violated[0]}. This partial result is consistent with the impossibility "
            f"theorem: closing one or two gaps by adjusting the decision threshold "
            f"will widen the remaining gap. True fairness requires addressing "
            f"upstream data collection and structural inequity, not threshold tuning."
        )
    else:
        verdict = (
            f"{model} appears to satisfy all three criteria on this test set. "
            f"Interpret this cautiously: the impossibility theorem still applies, "
            f"and near-parity on a held-out sample may not hold under distribution "
            f"shift or on subpopulations not represented in the test set."
        )

    print(f"\n  Verdict:\n  {verdict}")
    return verdict
