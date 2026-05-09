"""
PDF report generation for the bias-auditor pipeline using fpdf2.
"""

from fpdf import FPDF
from pathlib import Path
from datetime import date

_THRESHOLD = 0.05
_PAGE_W    = 210   # A4 width in mm
_MARGIN    = 15


class _PDF(FPDF):
    def __init__(self, dataset_name, model_name):
        super().__init__(format="A4")
        self._dataset   = dataset_name
        self._model     = model_name
        self._gen_date  = date.today().isoformat()
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(_MARGIN, _MARGIN, _MARGIN)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, f"Bias Auditor Report  |  {self._dataset}  |  {self._model}", align="L")
        self.ln(0)
        self.set_draw_color(180, 180, 180)
        self.line(_MARGIN, self.get_y() + 1, _PAGE_W - _MARGIN, self.get_y() + 1)
        self.ln(6)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 10, f"Page {self.page_no()}  |  Generated {self._gen_date}", align="C")
        self.set_text_color(0, 0, 0)


def _h1(pdf, text):
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(60, 100, 180)
    pdf.line(_MARGIN, pdf.get_y(), _PAGE_W - _MARGIN, pdf.get_y())
    pdf.ln(4)
    pdf.set_text_color(0, 0, 0)


def _h2(pdf, text):
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(50, 50, 80)
    pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_text_color(0, 0, 0)


def _body(pdf, text):
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, text)
    pdf.ln(2)


def _row_bg(pdf, col_widths, row_data, fill_color=None, text_color=(0, 0, 0), bold=False):
    """Render one table row; fill_color is an (R,G,B) tuple or None."""
    if fill_color:
        pdf.set_fill_color(*fill_color)
    if bold:
        pdf.set_font("Helvetica", "B", 9)
    else:
        pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*text_color)

    for i, (w, cell) in enumerate(zip(col_widths, row_data)):
        fill = fill_color is not None
        pdf.cell(w, 7, str(cell), border=1, fill=fill)
    pdf.ln()
    pdf.set_text_color(0, 0, 0)
    pdf.set_fill_color(255, 255, 255)


def _metric_table(pdf, rows, col_widths, headers):
    """Generic bordered table with a shaded header row."""
    _row_bg(pdf, col_widths, headers, fill_color=(210, 220, 240), bold=True)
    for row in rows:
        _row_bg(pdf, col_widths, row)
    pdf.ln(3)


def generate_report(dataset_name, model_name, sensitive_attr,
                    audit_results, perf_metrics, group_perf_df, output_path):
    """Generate an A4 PDF bias-audit report.

    Args:
        dataset_name:   Human-readable dataset label, e.g. 'COMPAS'.
        model_name:     Human-readable model label, e.g. 'XGBoost'.
        sensitive_attr: Protected attribute used, e.g. 'race'.
        audit_results:  dict returned by audit.run_full_audit.
        perf_metrics:   dict returned by train.evaluate_model.
        group_perf_df:  pd.DataFrame returned by train.evaluate_by_group.
        output_path:    Destination file path (str or Path).

    Returns:
        Path to the written PDF.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf = _PDF(dataset_name, model_name)

    # ── Title page ──────────────────────────────────────────────────────
    pdf.add_page()
    pdf.ln(20)
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 14, "Bias Auditor", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, "Algorithmic Fairness & Explainability Report", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(50, 50, 50)
    for label, value in [
        ("Dataset",            dataset_name),
        ("Model",              model_name),
        ("Sensitive attribute", sensitive_attr),
        ("Generated",          date.today().isoformat()),
    ]:
        pdf.cell(60, 8, f"{label}:", new_x="RIGHT", new_y="TMARGIN")
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, value, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)

    pdf.ln(10)

    # Status summary box
    warnings = [k for k, v in audit_results.items()
                if k != "model" and isinstance(v, float) and v >= _THRESHOLD]
    n_warn = len(warnings)

    if n_warn == 0:
        box_color = (200, 240, 210)
        status_text = "All four fairness metrics PASS (gap < 0.05)."
    elif n_warn <= 2:
        box_color = (255, 243, 205)
        status_text = f"{n_warn} of 4 fairness metric(s) exceed the 0.05 threshold."
    else:
        box_color = (255, 210, 210)
        status_text = f"{n_warn} of 4 fairness metrics exceed the 0.05 threshold -- review required."

    pdf.set_fill_color(*box_color)
    pdf.set_draw_color(150, 150, 150)
    x0 = _MARGIN
    y0 = pdf.get_y()
    box_w = _PAGE_W - 2 * _MARGIN
    pdf.rect(x0, y0, box_w, 16, style="FD")
    pdf.set_xy(x0 + 4, y0 + 4)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(box_w - 8, 8, status_text)
    pdf.ln(20)
    pdf.set_text_color(0, 0, 0)
    pdf.set_draw_color(0, 0, 0)

    # ── Section 1: Overall Performance ──────────────────────────────────
    pdf.add_page()
    _h1(pdf, "1.  Overall Model Performance")
    _body(pdf, (
        f"The table below shows aggregate classification metrics for {model_name} "
        f"evaluated on the held-out test set of {dataset_name}. These numbers "
        f"mask group-level disparities covered in subsequent sections."
    ))

    perf_rows = [
        ("Accuracy",  f"{perf_metrics.get('accuracy',  'N/A'):.4f}"),
        ("Precision", f"{perf_metrics.get('precision', 'N/A'):.4f}"),
        ("Recall",    f"{perf_metrics.get('recall',    'N/A'):.4f}"),
        ("F1 Score",  f"{perf_metrics.get('f1',        'N/A'):.4f}"),
        ("ROC-AUC",   f"{perf_metrics.get('roc_auc',   'N/A'):.4f}"),
    ]
    _metric_table(pdf, perf_rows, col_widths=[80, 50],
                  headers=["Metric", "Value"])

    # ── Section 2: Fairness Audit ────────────────────────────────────────
    _h1(pdf, "2.  Fairness Audit Verdict")
    _body(pdf, (
        f"Each metric is compared against a 0.05 threshold. A gap above this "
        f"threshold receives a WARNING verdict. Results are based on the "
        f"'{sensitive_attr}' attribute."
    ))

    _metric_labels = {
        "demographic_parity_gap": "Demographic Parity",
        "equalized_odds_gap":     "Equalized Odds",
        "fpr_gap":                "FPR Gap",
        "predictive_parity_gap":  "Predictive Parity",
    }

    # Table header
    col_w = [70, 30, 40]
    _row_bg(pdf, col_w, ["Metric", "Gap", "Verdict"],
            fill_color=(210, 220, 240), bold=True)

    for key, label in _metric_labels.items():
        val     = audit_results.get(key, float("nan"))
        verdict = "PASS" if val < _THRESHOLD else "WARNING"
        if verdict == "WARNING":
            fill  = (255, 210, 210)
            tc    = (180, 20, 20)
        else:
            fill  = (200, 240, 210)
            tc    = (20, 120, 40)
        pdf.set_fill_color(*fill)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(col_w[0], 7, label, border=1, fill=True)
        pdf.cell(col_w[1], 7, f"{val:.4f}", border=1, fill=True, align="R")
        pdf.set_text_color(*tc)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(col_w[2], 7, verdict, border=1, fill=True, align="C")
        pdf.ln()
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # ── Section 3: Group Performance ────────────────────────────────────
    _h1(pdf, "3.  Group-Level Performance")
    _body(pdf, (
        f"The table below breaks down accuracy, false positive rate (FPR), and "
        f"false negative rate (FNR) per {sensitive_attr} group.  The group with "
        f"the highest FPR is highlighted in red."
    ))

    if group_perf_df is not None and len(group_perf_df) > 0:
        cols = ["group", "n", "accuracy", "fpr", "fnr"]
        present = [c for c in cols if c in group_perf_df.columns]
        gdf = group_perf_df[present].copy()

        max_fpr = gdf["fpr"].max() if "fpr" in gdf.columns else None

        cw = [55, 18, 28, 22, 22][:len(present)]
        hdrs = [c.upper() for c in present]
        _row_bg(pdf, cw, hdrs, fill_color=(210, 220, 240), bold=True)

        for _, row in gdf.iterrows():
            is_max = ("fpr" in row) and (row["fpr"] == max_fpr)
            fill   = (255, 220, 220) if is_max else None
            vals   = [str(row[c]) for c in present]
            _row_bg(pdf, cw, vals, fill_color=fill)

        pdf.ln(3)

    # ── Section 4: Key Findings ──────────────────────────────────────────
    _h1(pdf, "4.  Key Findings and Recommendations")

    _h2(pdf, "4.1  Impossibility Theorem Context")
    _body(pdf, (
        "Chouldechova (2017) proved that when the base rate of the positive "
        "class differs between demographic groups, no classifier can simultaneously "
        "satisfy demographic parity, equal FPR, and predictive parity. This is "
        "not an engineering failure -- it is a mathematical constraint. Deployers "
        "must explicitly decide which fairness criterion to prioritise and be "
        "accountable for the trade-off."
    ))

    _h2(pdf, "4.2  Observed Disparities")
    dp = audit_results.get("demographic_parity_gap", 0)
    eo = audit_results.get("equalized_odds_gap", 0)
    fp = audit_results.get("fpr_gap", 0)
    pp = audit_results.get("predictive_parity_gap", 0)

    findings_lines = []
    if dp >= _THRESHOLD:
        findings_lines.append(
            f"- Demographic Parity gap {dp:.4f}: the model selects the positive "
            f"class at significantly different rates across {sensitive_attr} groups."
        )
    if eo >= _THRESHOLD:
        findings_lines.append(
            f"- Equalized Odds gap {eo:.4f}: error rates (TPR or FPR) differ "
            f"materially between groups."
        )
    if fp >= _THRESHOLD:
        findings_lines.append(
            f"- FPR gap {fp:.4f}: one group is flagged as high-risk at a "
            f"substantially higher rate than another when they are not truly high-risk."
        )
    if pp >= _THRESHOLD:
        findings_lines.append(
            f"- Predictive Parity gap {pp:.4f}: the reliability of a positive "
            f"prediction differs across groups."
        )
    if not findings_lines:
        findings_lines.append("All four metrics pass the 0.05 threshold on this test set.")

    _body(pdf, "\n".join(findings_lines))

    _h2(pdf, "4.3  Recommendations")
    _body(pdf, (
        "1.  Resampling / reweighting: address class imbalance within each "
        "demographic group to reduce FPR disparity.\n"
        "2.  Threshold calibration: set group-specific decision thresholds to "
        "equalise FPR or FNR -- but note that closing one gap will widen another "
        "(see impossibility theorem above).\n"
        "3.  Feature audit: examine SHAP disparity features to identify proxy "
        "variables that encode protected-attribute information.\n"
        "4.  Upstream data collection: the most durable fix is to address "
        "structural inequity in the data-generating process itself.\n"
        "5.  Governance: document the chosen fairness criterion and the accepted "
        "trade-off before any deployment decision."
    ))

    pdf.output(str(output_path))
    print(f"[report] PDF saved -> {output_path}")
    return output_path
