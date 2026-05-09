"""
SHAP-based explainability utilities for the bias-auditor pipeline.

All plot functions save to disk and return the file path(s). Figures are
closed after saving so this module is safe to import in both notebook and
headless-script contexts.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.metrics import precision_score


# ── Helpers ────────────────────────────────────────────────────────────

def _to_2d_explanation(explanation):
    """Normalise a potentially 3-D binary-classifier Explanation to 2-D.

    TreeExplainer on XGBoost binary classifiers can return shape
    (n, f, 2). We keep only the positive-class slice (index 1).
    """
    if explanation.values.ndim != 3:
        return explanation

    base = np.asarray(explanation.base_values)
    base_pos = base[:, 1] if base.ndim == 2 else base

    return shap.Explanation(
        values=explanation.values[:, :, 1],
        base_values=base_pos,
        data=explanation.data,
        feature_names=explanation.feature_names,
    )


# ── Public API ─────────────────────────────────────────────────────────

def compute_shap_values(model, X, model_type):
    """Compute SHAP values using the appropriate explainer.

    Uses shap.TreeExplainer for tree-based models (exact, fast) and
    shap.LinearExplainer for linear models (uses a background masker).
    Returns a shap.Explanation object whose .values attribute is always
    shape (n_samples, n_features) for the positive class.

    Args:
        model:      Fitted sklearn-compatible model.
        X:          Feature matrix (pd.DataFrame preferred for named features).
        model_type: 'tree' or 'linear'.

    Returns:
        (explainer, shap.Explanation) tuple.
    """
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
    elif model_type == "linear":
        masker = shap.maskers.Independent(X, max_samples=min(100, len(X)))
        explainer = shap.LinearExplainer(model, masker)
    else:
        raise ValueError(f"model_type must be 'tree' or 'linear', got {model_type!r}")

    explanation = explainer(X)
    explanation = _to_2d_explanation(explanation)

    print(
        f"[explain] {model_type} SHAP: shape {explanation.values.shape}  "
        f"base ~{float(np.mean(explanation.base_values)):.3f}"
    )
    return explainer, explanation


def shap_feature_importance(shap_values, feature_names, model_name):
    """Compute global feature importance as mean absolute SHAP value per feature.

    Args:
        shap_values:   shap.Explanation object or (n_samples, n_features) array.
        feature_names: List of feature name strings.
        model_name:    Label used in printed output.

    Returns:
        pd.DataFrame with columns 'feature' and 'mean_abs_shap', sorted descending.
    """
    vals = shap_values.values if hasattr(shap_values, "values") else np.asarray(shap_values)
    mean_abs = np.abs(vals).mean(axis=0)

    df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    df["mean_abs_shap"] = df["mean_abs_shap"].round(5)

    print(f"\n[explain] Top 10 features -- {model_name}")
    print(df.head(10).to_string(index=False))
    return df


def shap_by_group(model, X_test, y_test, sensitive, feature_names, model_type, model_name):
    """Compute SHAP values separately for each demographic group.

    Enables group-level explanations that reveal whether the same features
    drive predictions differently for different subpopulations.

    Args:
        model:         Fitted sklearn-compatible model.
        X_test:        Test feature matrix (pd.DataFrame).
        y_test:        True binary labels (used for reporting only).
        sensitive:     Protected-attribute Series aligned with X_test.
        feature_names: List of feature name strings.
        model_type:    'tree' or 'linear'.
        model_name:    Label for printed output.

    Returns:
        dict: group_name -> {'shap_values': shap.Explanation, 'X': X_subset}
    """
    sens_arr = np.asarray(sensitive)
    result = {}

    for group in sorted(np.unique(sens_arr)):
        mask = sens_arr == group
        n = int(mask.sum())
        if n < 5:
            print(f"[explain] Skipping '{group}' (n={n}).")
            continue

        X_group = X_test.iloc[mask] if hasattr(X_test, "iloc") else X_test[mask]

        _, explanation = compute_shap_values(model, X_group, model_type)
        result[group] = {"shap_values": explanation, "X": X_group}
        print(f"[explain] Group '{group}': n={n}")

    return result


def plot_beeswarm_by_group(shap_by_group_dict, feature_names, model_name, save_dir):
    """Generate and save a SHAP beeswarm plot for each demographic group.

    Shows the top 10 most impactful features for each group's predictions,
    coloured by feature value. One PNG per group is saved to save_dir.

    Args:
        shap_by_group_dict: dict from shap_by_group().
        feature_names:      List of feature name strings.
        model_name:         Used in file names and figure titles.
        save_dir:           Path-like directory for PNG output.

    Returns:
        List of Path objects for each saved file.
    """
    save_dir = Path(save_dir)
    saved = []

    for group, data in shap_by_group_dict.items():
        explanation = data["shap_values"]
        safe = group.replace(" ", "_").replace("-", "_")
        fname = save_dir / f"beeswarm_{model_name}_{safe}.png"

        plt.figure()
        shap.plots.beeswarm(explanation, max_display=10, show=False)
        fig = plt.gcf()
        fig.suptitle(
            f"{model_name} -- {group}  (n={len(explanation)})",
            fontsize=10, y=1.01,
        )
        fig.savefig(str(fname), bbox_inches="tight", dpi=150)
        plt.close(fig)

        print(f"[explain] Beeswarm -> {fname.name}")
        saved.append(fname)

    return saved


def plot_global_importance(shap_values, feature_names, model_name, save_dir):
    """Plot and save a global SHAP feature importance bar chart (top 15 features).

    Bars represent mean |SHAP value| across all samples. Built with
    matplotlib so it renders correctly outside a notebook.

    Args:
        shap_values:   shap.Explanation or (n_samples, n_features) array.
        feature_names: List of feature name strings.
        model_name:    Used in the chart title and output file name.
        save_dir:      Path-like directory for PNG output.

    Returns:
        Path to the saved PNG file.
    """
    save_dir = Path(save_dir)
    imp = shap_feature_importance(shap_values, feature_names, model_name)
    top = imp.head(15)

    colors = plt.cm.Blues_r(np.linspace(0.25, 0.85, len(top)))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color=colors[::-1])
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title(f"Global Feature Importance -- {model_name}", fontsize=13, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.tight_layout()

    fname = save_dir / f"global_importance_{model_name.replace(' ', '_')}.png"
    fig.savefig(str(fname), dpi=150)
    plt.close(fig)

    print(f"[explain] Global importance -> {fname.name}")
    return fname


def disparity_features(shap_by_group_dict, feature_names, group_a, group_b):
    """Compare per-feature mean absolute SHAP values between two groups.

    Identifies features whose contribution to model predictions differs
    most between group_a and group_b. A large gap for a feature like
    priors_count indicates that feature drives the model more strongly for
    one group -- a form of proxy discrimination even when race is not a
    direct model input.

    Args:
        shap_by_group_dict: dict from shap_by_group().
        feature_names:      List of feature name strings.
        group_a:            First group name (e.g. 'African-American').
        group_b:            Second group name (e.g. 'Caucasian').

    Returns:
        pd.DataFrame with columns: feature, shap_<a>, shap_<b>,
        difference (a minus b), abs_difference -- sorted by abs_difference desc.
    """
    def _mean_abs(name):
        sv = shap_by_group_dict[name]["shap_values"]
        vals = sv.values if hasattr(sv, "values") else np.asarray(sv)
        return np.abs(vals).mean(axis=0)

    ma_a = _mean_abs(group_a)
    ma_b = _mean_abs(group_b)

    # Sanitise column labels
    label_a = group_a.replace("-", "_").replace(" ", "_")[:16]
    label_b = group_b.replace("-", "_").replace(" ", "_")[:16]

    df = pd.DataFrame({
        "feature":        feature_names,
        f"shap_{label_a}": np.round(ma_a, 5),
        f"shap_{label_b}": np.round(ma_b, 5),
        "difference":     np.round(ma_a - ma_b, 5),
        "abs_difference": np.round(np.abs(ma_a - ma_b), 5),
    }).sort_values("abs_difference", ascending=False).reset_index(drop=True)

    print(f"\n[explain] Top 10 disparity features ({group_a} vs {group_b}):")
    print(df.head(10).to_string(index=False))
    return df
