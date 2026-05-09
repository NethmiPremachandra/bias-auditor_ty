"""
Streamlit bias-auditor dashboard.

Run from the project root:
    streamlit run app/dashboard.py
"""

import contextlib
import io
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import confusion_matrix

# ── path setup ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest     import load_compas, load_adult
from src.preprocess import preprocess_compas, preprocess_adult, split_data
from src.train      import evaluate_model, evaluate_by_group
from src.audit      import run_full_audit, compute_metric_frame
from src.explain    import compute_shap_values, shap_feature_importance, disparity_features
from src.report     import generate_report

# ── constants ───────────────────────────────────────────────────────────
_THRESHOLD = 0.05

_MODEL_FILES = {
    ("COMPAS",           "Logistic Regression"): "compas_lr.pkl",
    ("COMPAS",           "XGBoost"):             "compas_xgb.pkl",
    ("UCI Adult Income", "Logistic Regression"): "adult_lr.pkl",
    ("UCI Adult Income", "XGBoost"):             "adult_xgb.pkl",
}
_MODEL_TYPE  = {"Logistic Regression": "linear", "XGBoost": "tree"}
_DATA_FILES  = {
    "COMPAS":           "data/raw/compas-scores-two-years.csv",
    "UCI Adult Income": "data/raw/adult.data",
}
_METRIC_LABELS = {
    "demographic_parity_gap": "Demographic Parity",
    "equalized_odds_gap":     "Equalized Odds",
    "fpr_gap":                "FPR Gap",
    "predictive_parity_gap":  "Predictive Parity",
}
_LAYOUT = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family="sans-serif", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
)

st.set_page_config(
    page_title="Bias Auditor",
    page_icon="scales",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── helpers ─────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        yield


def _chart(fig):
    fig.update_layout(**_LAYOUT)
    return fig


def _bar(x, y, title, x_label="", y_label="", color="#4C72B0", horizontal=False):
    if horizontal:
        fig = go.Figure(go.Bar(y=x, x=y, orientation="h", marker_color=color))
        fig.update_layout(xaxis_title=y_label, yaxis_title=x_label, title=title)
    else:
        fig = go.Figure(go.Bar(x=x, y=y, marker_color=color))
        fig.update_layout(xaxis_title=x_label, yaxis_title=y_label, title=title)
    return _chart(fig)


# ── cached loaders ───────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_compas_tensors():
    path = PROJECT_ROOT / _DATA_FILES["COMPAS"]
    with _quiet():
        df = load_compas(path)
    sensitive_race = df["race"].copy()
    sensitive_sex  = df["sex"].copy()
    with _quiet():
        X, y, _ = preprocess_compas(df)
    return X, y, sensitive_race, sensitive_sex


@st.cache_data(show_spinner=False)
def _load_adult_tensors():
    path = PROJECT_ROOT / _DATA_FILES["UCI Adult Income"]
    with _quiet():
        df = load_adult(path)
    sensitive_race = df["race"].copy()
    sensitive_sex  = df["sex"].copy()
    with _quiet():
        X, y, _ = preprocess_adult(df)
    return X, y, sensitive_race, sensitive_sex


def _get_tensors(dataset_name):
    if dataset_name == "COMPAS":
        return _load_compas_tensors()
    return _load_adult_tensors()


@st.cache_data(show_spinner=False)
def _get_splits(dataset_name, sensitive_attr):
    X, y, sens_race, sens_sex = _get_tensors(dataset_name)
    sensitive = sens_race if sensitive_attr == "race" else sens_sex
    with _quiet():
        X_tr, X_te, y_tr, y_te, s_tr, s_te = split_data(X, y, sensitive)
    return X_tr, X_te, y_tr, y_te, s_tr, s_te


@st.cache_resource(show_spinner=False)
def _load_model(model_key):
    pkl = PROJECT_ROOT / "models" / model_key
    if not (PROJECT_ROOT / "models" / model_key).exists():
        return None
    return joblib.load(PROJECT_ROOT / "models" / model_key)


@st.cache_data(show_spinner=False)
def _cached_audit(dataset_name, model_file, sensitive_attr):
    _, X_te, _, y_te, _, s_te = _get_splits(dataset_name, sensitive_attr)
    model = _load_model(model_file)
    with _quiet():
        audit  = run_full_audit(model, X_te, y_te, s_te, model_file)
        perf   = evaluate_model(model, X_te, y_te, model_file)
        grp_df = evaluate_by_group(model, X_te, y_te, s_te, model_file)
        mf     = compute_metric_frame(model, X_te, y_te, s_te, model_file)
    mf_df = mf.by_group.copy()
    return audit, grp_df, perf, mf_df


@st.cache_data(show_spinner=False)
def _cached_shap(dataset_name, model_file, sensitive_attr, n=500):
    _, X_te, _, y_te, _, s_te = _get_splits(dataset_name, sensitive_attr)
    model = _load_model(model_file)
    mtype = _MODEL_TYPE["XGBoost"] if "xgb" in model_file else "linear"

    rng   = np.random.default_rng(42)
    idx   = rng.choice(len(X_te), size=min(n, len(X_te)), replace=False)
    X_s   = X_te.iloc[idx]
    s_s   = np.asarray(s_te)[idx]

    with _quiet():
        _, explanation = compute_shap_values(model, X_s, mtype)

    groups_data = {}
    for group in np.unique(s_s):
        mask = s_s == group
        if mask.sum() < 5:
            continue
        g_vals = explanation.values[mask]
        g_base = explanation.base_values[mask] if explanation.base_values.ndim == 1 else explanation.base_values[mask]
        g_data = explanation.data[mask]
        groups_data[group] = {
            "values":      g_vals,
            "base_values": np.asarray(g_base),
            "data":        g_data,
        }

    return {
        "values":       explanation.values,
        "base_values":  np.asarray(explanation.base_values),
        "data":         explanation.data,
        "feature_names": list(explanation.feature_names),
        "groups":       groups_data,
        "sensitive":    s_s,
    }


@st.cache_data(show_spinner=False)
def _cached_confusion_matrices(dataset_name, model_file, sensitive_attr):
    _, X_te, _, y_te, _, s_te = _get_splits(dataset_name, sensitive_attr)
    model = _load_model(model_file)
    y_pred = model.predict(X_te)
    y_true = np.asarray(y_te)
    sens   = np.asarray(s_te)
    cms = {}
    for group in sorted(np.unique(sens)):
        mask = sens == group
        cms[group] = confusion_matrix(y_true[mask], y_pred[mask], labels=[0, 1])
    return cms


# ── sidebar ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Bias Auditor")
    st.markdown("---")

    dataset_name   = st.selectbox("Dataset",   ["COMPAS", "UCI Adult Income"])
    model_choice   = st.selectbox("Model",      ["Logistic Regression", "XGBoost"])
    sensitive_attr = st.selectbox("Sensitive attribute", ["race", "sex"])

    model_file = _MODEL_FILES.get((dataset_name, model_choice))

    st.markdown("---")
    with st.expander("About"):
        st.markdown(
            "**Bias Auditor** computes Fairlearn-based fairness metrics and "
            "SHAP explanations for two datasets (COMPAS recidivism, UCI Adult "
            "Income) across two model types.  \n\n"
            "Fairness criteria evaluated:  \n"
            "- Demographic Parity  \n"
            "- Equalized Odds  \n"
            "- FPR Gap  \n"
            "- Predictive Parity  \n\n"
            "Threshold for WARNING: **0.05**"
        )

# ── guard: data files ────────────────────────────────────────────────────

data_path = PROJECT_ROOT / _DATA_FILES[dataset_name]
if not data_path.exists():
    st.error(
        f"Data file not found: `{data_path.relative_to(PROJECT_ROOT)}`  \n"
        "Download instructions are in `data/README.md`."
    )
    st.stop()

# ── guard: model file ────────────────────────────────────────────────────

model_pkl_path = PROJECT_ROOT / "models" / model_file
if not model_pkl_path.exists():
    st.error(
        f"Model file not found: `models/{model_file}`  \n"
        "Run `notebooks/02_modeling.ipynb` to train and save models."
    )
    st.stop()

# ── load everything ──────────────────────────────────────────────────────

with st.spinner("Loading data and running audit…"):
    X_tr, X_te, y_tr, y_te, s_tr, s_te = _get_splits(dataset_name, sensitive_attr)
    model = _load_model(model_file)
    audit, grp_df, perf, mf_df = _cached_audit(dataset_name, model_file, sensitive_attr)

# ── tabs ─────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "Fairness Audit",
    "Group Performance",
    "Explainability",
    "Fairness Report",
])

# ════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════
with tab1:
    st.header(f"{dataset_name}  |  {model_choice}  |  sensitive: {sensitive_attr}")

    sens_arr = np.asarray(s_te)
    n_groups = len(np.unique(sens_arr))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test rows",   f"{len(X_te):,}")
    c2.metric("Groups",      n_groups)
    c3.metric("Accuracy",    f"{perf['accuracy']:.4f}")
    c4.metric("ROC-AUC",     f"{perf['roc_auc']:.4f}")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    # Demographic distribution
    groups, counts = np.unique(sens_arr, return_counts=True)
    with col_left:
        fig = _bar(
            groups.tolist(), counts.tolist(),
            title=f"Demographic Distribution ({sensitive_attr})",
            x_label=sensitive_attr, y_label="Count",
            color="#4C72B0",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Base rate per group
    y_arr = np.asarray(y_te)
    base_rates = [float(y_arr[sens_arr == g].mean()) for g in groups]
    with col_right:
        fig = _bar(
            groups.tolist(), base_rates,
            title=f"Base Rate (positive class) by {sensitive_attr}",
            x_label=sensitive_attr, y_label="Base rate",
            color="#DD8452",
        )
        st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════
# TAB 2 — FAIRNESS AUDIT
# ════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Fairness Audit")

    # Verdict table
    st.subheader("Verdict summary")
    verdict_rows = []
    for key, label in _METRIC_LABELS.items():
        val     = audit.get(key, float("nan"))
        verdict = "PASS" if val < _THRESHOLD else "WARNING"
        verdict_rows.append({"Metric": label, "Gap": round(val, 4), "Verdict": verdict})

    vdf = pd.DataFrame(verdict_rows)

    def _color_verdict(val):
        if val == "WARNING":
            return "background-color:#ffe0e0; color:#cc0000; font-weight:bold"
        return "background-color:#e0f4e0; color:#006600; font-weight:bold"

    st.dataframe(
        vdf.style.applymap(_color_verdict, subset=["Verdict"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Metric charts")

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    groups_list = mf_df.index.tolist()

    # Selection rate
    with col1:
        sr = mf_df["selection_rate"].tolist() if "selection_rate" in mf_df.columns else []
        fig = _bar(groups_list, sr, "Selection Rate by Group",
                   y_label="Selection rate", color="#4C72B0")
        st.plotly_chart(fig, use_container_width=True)

    # TPR + FPR side by side
    with col2:
        fig = go.Figure()
        if "recall" in mf_df.columns:
            fig.add_trace(go.Bar(name="TPR (recall)", x=groups_list,
                                 y=mf_df["recall"].tolist(), marker_color="#4C72B0"))
        if "fpr" in mf_df.columns:
            fig.add_trace(go.Bar(name="FPR", x=groups_list,
                                 y=mf_df["fpr"].tolist(), marker_color="#DD8452"))
        fig.update_layout(barmode="group", title="TPR and FPR by Group",
                          yaxis_title="Rate")
        st.plotly_chart(_chart(fig), use_container_width=True)

    # FPR per group (standalone)
    with col3:
        fpr_vals = mf_df["fpr"].tolist() if "fpr" in mf_df.columns else []
        fig = _bar(groups_list, fpr_vals, "False Positive Rate by Group",
                   y_label="FPR", color="#C44E52")
        st.plotly_chart(fig, use_container_width=True)

    # Precision per group
    with col4:
        prec_vals = mf_df["precision"].tolist() if "precision" in mf_df.columns else []
        fig = _bar(groups_list, prec_vals, "Precision (PPV) by Group",
                   y_label="Precision", color="#55A868")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.info(
        "**Impossibility theorem (Chouldechova 2017)**  \n"
        "When base rates differ between groups, no classifier can simultaneously "
        "satisfy demographic parity, equal FPR, and predictive parity. "
        "A WARNING on multiple criteria is a mathematical consequence of unequal "
        "prevalence, not solely an engineering failure. Deployers must explicitly "
        "choose which error asymmetry they will accept."
    )

# ════════════════════════════════════════════════════════════════════════
# TAB 3 — GROUP PERFORMANCE
# ════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Group-Level Performance")

    if grp_df is not None and len(grp_df) > 0:
        st.subheader("Accuracy / FPR / FNR per group")

        fig = go.Figure()
        grp_groups = grp_df["group"].tolist()
        for metric, color in [("accuracy", "#4C72B0"), ("fpr", "#C44E52"), ("fnr", "#DD8452")]:
            if metric in grp_df.columns:
                fig.add_trace(go.Bar(
                    name=metric.upper(),
                    x=grp_groups,
                    y=grp_df[metric].tolist(),
                    marker_color=color,
                ))
        fig.update_layout(barmode="group", title="Performance Metrics by Group", yaxis_title="Value")
        st.plotly_chart(_chart(fig), use_container_width=True)

        st.markdown("---")
        st.subheader("Raw numbers")
        st.dataframe(grp_df.drop(columns=["model"], errors="ignore"),
                     use_container_width=True, hide_index=True)

        # Confusion matrices
        st.markdown("---")
        st.subheader("Confusion matrices")
        with st.spinner("Computing confusion matrices…"):
            cms = _cached_confusion_matrices(dataset_name, model_file, sensitive_attr)

        grp_keys = list(cms.keys())
        n_cols = min(3, len(grp_keys))
        cols   = st.columns(n_cols)

        for i, group in enumerate(grp_keys):
            cm = cms[group]
            fig = go.Figure(go.Heatmap(
                z=cm[::-1],
                x=["Pred 0", "Pred 1"],
                y=["True 1", "True 0"],
                colorscale="Blues",
                text=cm[::-1].astype(str),
                texttemplate="%{text}",
                showscale=False,
            ))
            fig.update_layout(
                title=f"{group}",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                margin=dict(l=10, r=10, t=40, b=10),
                plot_bgcolor="white",
                paper_bgcolor="white",
            )
            with cols[i % n_cols]:
                st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════
# TAB 4 — EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("SHAP Explainability")

    with st.spinner("Computing SHAP values on 500-row sample…"):
        shap_data = _cached_shap(dataset_name, model_file, sensitive_attr)

    feature_names = shap_data["feature_names"]
    shap_vals     = shap_data["values"]
    base_vals     = shap_data["base_values"]
    data_vals     = shap_data["data"]
    groups_shap   = shap_data["groups"]

    # Global importance
    st.subheader("Global Feature Importance (mean |SHAP|)")
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order    = np.argsort(mean_abs)[::-1][:15]
    top_feat = [feature_names[i] for i in order]
    top_vals = [round(float(mean_abs[i]), 5) for i in order]

    fig = go.Figure(go.Bar(
        y=top_feat[::-1],
        x=top_vals[::-1],
        orientation="h",
        marker_color="#4C72B0",
    ))
    fig.update_layout(title="Top 15 Features (global)", xaxis_title="Mean |SHAP value|")
    st.plotly_chart(_chart(fig), use_container_width=True)

    st.markdown("---")

    # Per-group beeswarm
    st.subheader("SHAP Beeswarm by Group")
    available_groups = list(groups_shap.keys())
    if available_groups:
        selected_group = st.selectbox("Select group", available_groups)
        g     = groups_shap[selected_group]
        g_exp = shap.Explanation(
            values      = g["values"],
            base_values = g["base_values"],
            data        = g["data"],
            feature_names = feature_names,
        )
        buf = io.BytesIO()
        plt.figure()
        shap.plots.beeswarm(g_exp, max_display=10, show=False)
        plt.gcf().suptitle(
            f"{model_choice} — {selected_group}  (n={len(g['values'])})",
            fontsize=10, y=1.01,
        )
        plt.gcf().savefig(buf, format="png", bbox_inches="tight", dpi=150)
        buf.seek(0)
        plt.close()
        st.image(buf, use_container_width=True)
    else:
        st.warning("No groups with sufficient samples found.")

    st.markdown("---")

    # Disparity table
    st.subheader("Feature Disparity Between Groups")
    if len(available_groups) >= 2:
        largest_group = max(available_groups,
                            key=lambda g: len(groups_shap[g]["values"]))
        compare_group = st.selectbox(
            "Compare group vs largest group",
            [g for g in available_groups if g != largest_group],
        )

        # Build Explanation objects for disparity_features
        def _make_exp(g_key):
            g = groups_shap[g_key]
            return shap.Explanation(
                values       = g["values"],
                base_values  = g["base_values"],
                data         = g["data"],
                feature_names= feature_names,
            )

        sbg_dict = {
            compare_group: {"shap_values": _make_exp(compare_group)},
            largest_group: {"shap_values": _make_exp(largest_group)},
        }
        with _quiet():
            disp_df = disparity_features(sbg_dict, feature_names,
                                         compare_group, largest_group)

        st.dataframe(disp_df.head(20), use_container_width=True, hide_index=True)
    else:
        st.info("Need at least two groups to show disparity.")

# ════════════════════════════════════════════════════════════════════════
# TAB 5 — FAIRNESS REPORT
# ════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Fairness Report")

    warnings_list = [_METRIC_LABELS[k] for k, v in audit.items()
                     if k != "model" and isinstance(v, float) and v >= _THRESHOLD]
    passed_list   = [_METRIC_LABELS[k] for k, v in audit.items()
                     if k != "model" and isinstance(v, float) and v < _THRESHOLD]

    st.subheader("Key Findings")

    if warnings_list:
        st.error(
            f"**{len(warnings_list)} fairness metric(s) exceed the 0.05 threshold:**  \n"
            + "  \n".join(f"- {m}" for m in warnings_list)
        )
    if passed_list:
        st.success(
            f"**{len(passed_list)} metric(s) pass:**  \n"
            + "  \n".join(f"- {m}" for m in passed_list)
        )

    st.markdown(
        f"**Dataset:** {dataset_name}  |  "
        f"**Model:** {model_choice}  |  "
        f"**Sensitive attribute:** {sensitive_attr}"
    )

    dp = audit.get("demographic_parity_gap", 0)
    eo = audit.get("equalized_odds_gap", 0)
    fp = audit.get("fpr_gap", 0)
    pp = audit.get("predictive_parity_gap", 0)

    st.markdown(f"""
| Metric | Gap | Verdict |
|---|---|---|
| Demographic Parity | {dp:.4f} | {"WARNING" if dp >= _THRESHOLD else "PASS"} |
| Equalized Odds     | {eo:.4f} | {"WARNING" if eo >= _THRESHOLD else "PASS"} |
| FPR Gap            | {fp:.4f} | {"WARNING" if fp >= _THRESHOLD else "PASS"} |
| Predictive Parity  | {pp:.4f} | {"WARNING" if pp >= _THRESHOLD else "PASS"} |
""")

    st.markdown(
        "> **Impossibility theorem (Chouldechova 2017):** When the base rate of the "
        "positive class differs between demographic groups, no classifier can "
        "simultaneously satisfy demographic parity, equal FPR, and predictive parity. "
        "Deployers must explicitly choose which error asymmetry they will accept."
    )

    st.markdown("---")
    st.subheader("Generate PDF Report")

    if st.button("Generate PDF Report"):
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(exist_ok=True)
        safe_ds  = dataset_name.replace(" ", "_")
        safe_mdl = model_choice.replace(" ", "_")
        out_path = reports_dir / f"report_{safe_ds}_{safe_mdl}_{sensitive_attr}.pdf"

        with st.spinner("Building PDF…"):
            generate_report(
                dataset_name   = dataset_name,
                model_name     = model_choice,
                sensitive_attr = sensitive_attr,
                audit_results  = audit,
                perf_metrics   = perf,
                group_perf_df  = grp_df,
                output_path    = out_path,
            )

        with open(out_path, "rb") as f:
            pdf_bytes = f.read()

        st.download_button(
            label     = "Download PDF",
            data      = pdf_bytes,
            file_name = out_path.name,
            mime      = "application/pdf",
        )
        st.success(f"Report saved to `{out_path.relative_to(PROJECT_ROOT)}`")
