# Bias Auditor

**An end-to-end fairness auditing tool for ML models — built to detect, measure, and explain algorithmic bias in real-world datasets.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.x-red?logo=xgboost&logoColor=white)
![Fairlearn](https://img.shields.io/badge/Fairlearn-0.13-purple)
![SHAP](https://img.shields.io/badge/SHAP-0.51-brightgreen)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b?logo=streamlit&logoColor=white)

---

## Overview

Bias Auditor is a Python toolkit that audits machine learning classifiers for demographic fairness across two real-world datasets — the ProPublica COMPAS recidivism dataset and the UCI Adult Income dataset. Algorithmic fairness matters because models trained on historically biased data can perpetuate and amplify inequality, with tangible consequences for individuals in criminal justice, employment, and lending contexts. This tool is designed for researchers, students, and ML practitioners who want to measure, visualise, and communicate bias — not ignore it.

---

## Key Features

- **Four fairness metrics** computed via Fairlearn: Demographic Parity, Equalized Odds, FPR Gap, and Predictive Parity
- **SHAP explainability** per demographic group using TreeExplainer (XGBoost) and LinearExplainer (Logistic Regression)
- **Disparity feature comparison** — identifies which features drive predictions differently across groups
- **Interactive Streamlit dashboard** with five tabs: Overview, Fairness Audit, Group Performance, Explainability, and Report
- **Auto-generated PDF fairness report** with colour-coded verdict tables, group performance breakdowns, and recommendations
- **Chouldechova impossibility theorem analysis** — explains mathematically why multiple fairness criteria cannot hold simultaneously when base rates differ

---

## Datasets

| Dataset | Source | Rows | Task | Sensitive attributes |
|---|---|---|---|---|
| COMPAS Recidivism | [ProPublica GitHub](https://github.com/propublica/compas-analysis/raw/master/compas-scores-two-years.csv) | 7,214 | Binary classification (two-year recidivism) | race, sex |
| UCI Adult Income | [UCI ML Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data) | 32,561 | Binary classification (income > $50K) | race, sex |

Download instructions are in [`data/README.md`](data/README.md).

---

## Project Structure

```
bias-auditor/
│
├── app/
│   └── dashboard.py          # Streamlit five-tab interactive dashboard
│
├── data/
│   ├── raw/                  # Place downloaded CSV files here (git-ignored)
│   └── README.md             # Data sources, column reference, download links
│
├── models/                   # Trained model .pkl files (git-ignored)
│
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis for both datasets
│   ├── 02_modeling.ipynb     # Model training and overall evaluation
│   ├── 03_fairness.ipynb     # Fairness audit with Fairlearn metrics
│   └── 04_shap.ipynb         # SHAP explainability and group disparity
│
├── reports/                  # Auto-generated PDF reports (created at runtime)
│
├── src/
│   ├── __init__.py
│   ├── audit.py              # Fairness metrics: MetricFrame, gaps, verdicts
│   ├── explain.py            # SHAP computation, beeswarm plots, disparity table
│   ├── ingest.py             # Data loading and validation utilities
│   ├── preprocess.py         # Feature engineering and train/test splitting
│   ├── report.py             # fpdf2 PDF report generator
│   ├── test_pipeline.py      # End-to-end smoke test for the full pipeline
│   └── train.py              # Model training and per-group evaluation
│
├── .gitignore
├── docker-compose.yml        # Docker setup for the Streamlit dashboard
├── ethics_statement.md       # Research ethics and responsible use statement
├── README.md                 # This file
└── requirements.txt          # Python dependencies
```

---

## Quickstart

**1. Clone the repository**

```bash
git clone https://github.com/your-username/bias-auditor.git
cd bias-auditor
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Download the data files**

Place both files in `data/raw/`:

| File | Download link |
|---|---|
| `compas-scores-two-years.csv` | https://github.com/propublica/compas-analysis/raw/master/compas-scores-two-years.csv |
| `adult.data` | https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data |

**5. Train the models**

Run `notebooks/02_modeling.ipynb` end-to-end. This saves four `.pkl` files to `models/`:
- `compas_lr.pkl`, `compas_xgb.pkl`
- `adult_lr.pkl`, `adult_xgb.pkl`

**6. Launch the dashboard**

```bash
streamlit run app/dashboard.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## How It Works

**Data ingestion and preprocessing.** `src/ingest.py` loads and cleans both datasets, stripping whitespace and binarising the income label for the Adult dataset. `src/preprocess.py` one-hot encodes categorical features (with XGBoost-safe column names), preserves the raw protected-attribute Series before encoding, and performs a stratified 70/30 train/test split using `split_data`.

**Model training.** `src/train.py` trains a Logistic Regression (balanced class weights, 1000 iterations) and an XGBoost classifier (100 estimators, max depth 4) for each dataset. Overall metrics — accuracy, precision, recall, F1, ROC-AUC — and per-group accuracy/FPR/FNR are computed on the held-out test set.

**Fairness audit.** `src/audit.py` wraps Fairlearn to compute four gap metrics across all demographic groups in the sensitive attribute. Each metric is tested against a 0.05 threshold and receives a PASS or WARNING verdict. `run_full_audit` returns a summary dictionary; `impossibility_summary` interprets the result through the Chouldechova theorem.

**Explainability.** `src/explain.py` computes SHAP values using `TreeExplainer` for XGBoost and `LinearExplainer` for Logistic Regression, normalising 3-D binary-classifier output to 2-D. Group-level SHAP values reveal whether the same features drive predictions differently for different subpopulations, and `disparity_features` quantifies that gap per feature.

---

## Fairness Metrics Explained

| Metric | What it measures | Fairlearn function | Ideal value |
|---|---|---|---|
| Demographic Parity | Gap in positive prediction rates (selection rates) across groups | `demographic_parity_difference` | 0.0 |
| Equalized Odds | Maximum of the TPR gap and FPR gap across groups | `equalized_odds_difference` | 0.0 |
| FPR Gap | Difference between the highest and lowest false positive rate across groups | Manual (via MetricFrame) | 0.0 |
| Predictive Parity | Gap in precision (PPV) across groups — reliability of a positive prediction | `precision_score` per group | 0.0 |

A gap below **0.05** is treated as PASS; at or above 0.05 it receives a WARNING.

---

## The Impossibility Theorem

Chouldechova (2017) proved that when the base rate of the positive class differs between demographic groups — as it does in both COMPAS and the Adult Income dataset — no classifier can simultaneously satisfy demographic parity, equal false positive rates, and predictive parity. This is not a failure of engineering; it is a mathematical constraint. In this project, the COMPAS XGBoost model flags African-American defendants at a higher false positive rate (≈ 0.38) than Caucasian defendants (≈ 0.21), while Caucasian defendants have a lower selection rate — a pattern consistent with the original ProPublica analysis. Attempting to close the FPR gap by adjusting the decision threshold will widen the predictive parity gap. Deployers must explicitly choose which error asymmetry they will accept and be transparent about that choice.

---

## Sample Results

See `reports/sample_report.pdf` for a full pre-generated audit report.

![Dashboard screenshot](reports/figures/dashboard_screenshot.png)

---

## Limitations

- **US-specific datasets.** COMPAS and the UCI Adult dataset reflect the US criminal justice system and US census income data. Findings should not be generalised to other jurisdictions without re-validation on local data.
- **Audits, not fixes.** This tool measures and reports bias; it does not eliminate it. Addressing bias requires changes to data collection practices, model design decisions, and policy — not just better measurement.
- **SHAP sampling.** SHAP values are computed on a 500-row sample of the test set for performance reasons. This reduces precision on large datasets and may not capture rare subgroup behaviour.
- **Contested definitions.** The four fairness metrics operationalise four different — and mutually incompatible — intuitions about what fairness means. No single metric, and no combination of metrics, fully captures the moral and social dimensions of algorithmic fairness.

---

## References

1. Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016). *Machine Bias.* ProPublica. https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing
2. Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. *Big Data, 5*(2), 153–163. https://doi.org/10.1089/big.2016.0047
3. Bird, S., et al. (2020). *Fairlearn: A toolkit for assessing and improving fairness in AI.* Microsoft. https://fairlearn.org
4. Becker, B., & Kohavi, R. (1996). *Adult Data Set.* UCI Machine Learning Repository. https://archive.ics.uci.edu/ml/datasets/adult
