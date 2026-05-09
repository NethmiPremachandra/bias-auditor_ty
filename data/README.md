# Data Sources

This directory holds raw and processed datasets used by the bias-auditor project. Data files are **not committed to this repository** for two reasons: (1) the raw files are large and would bloat the git history, and (2) some datasets carry redistribution restrictions that require users to download them directly from their original sources. All data must be downloaded manually and placed in the correct subdirectory before running any notebooks or pipeline scripts.

---

## COMPAS Recidivism Dataset

**Publisher:** ProPublica (2016)  
**Reference:** Angwin et al., *"Machine Bias"*, ProPublica, May 23 2016  
**Download:** [https://github.com/propublica/compas-analysis](https://github.com/propublica/compas-analysis)

### Overview

The COMPAS (Correctional Offender Management Profiling for Alternative Sanctions) dataset was compiled by ProPublica journalists during an investigative study into the algorithmic risk-scoring tool used by courts across the United States to assess the likelihood of a defendant reoffending. The investigation found that the tool's scores exhibited significant racial disparity, making this dataset a standard benchmark in algorithmic fairness research.

### Download Instructions

1. Visit the repository linked above.
2. Download the file `compas-scores-two-years.csv`.
3. Place it at: `data/raw/compas-scores-two-years.csv`

### Column Reference

| Column | Type | Description |
|---|---|---|
| `id` | integer | Unique defendant identifier |
| `race` | string | Defendant's self-reported race (e.g. African-American, Caucasian) |
| `sex` | string | Defendant's sex (Male / Female) |
| `age` | integer | Defendant's age at time of screening |
| `priors_count` | integer | Number of prior criminal charges |
| `decile_score` | integer | COMPAS risk score (1–10; higher = higher predicted risk) |
| `two_year_recid` | integer | Ground-truth recidivism within two years (1 = reoffended, 0 = did not) |

---

## UCI Adult Income Dataset

**Publisher:** UCI Machine Learning Repository  
**Original source:** U.S. Census Bureau, 1994 Census database  
**Curated by:** Ronny Kohavi and Barry Becker  
**Download:** [https://archive.ics.uci.edu/ml/machine-learning-databases/adult/](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/)

### Overview

The Adult Income dataset (also known as the "Census Income" dataset) contains demographic and employment information extracted from the 1994 U.S. Census. The prediction task is to determine whether an individual's annual income exceeds $50,000. It is one of the most widely used benchmarks for studying income inequality and fairness in classification models, particularly with respect to race and sex as protected attributes.

### Download Instructions

1. Visit the repository linked above.
2. Download both `adult.data` (training split) and `adult.test` (test split).
3. Place them at:
   - `data/raw/adult.data`
   - `data/raw/adult.test`

### Column Reference

| Column | Type | Description |
|---|---|---|
| `age` | integer | Age of the individual |
| `workclass` | string | Employment type (e.g. Private, Self-emp, Government) |
| `fnlwgt` | integer | Census sampling weight |
| `education` | string | Highest level of education attained |
| `education-num` | integer | Numeric encoding of education level |
| `marital-status` | string | Marital status |
| `occupation` | string | Occupation category |
| `relationship` | string | Relationship to household head |
| `race` | string | Self-reported race (e.g. White, Black, Asian-Pac-Islander) |
| `sex` | string | Sex (Male / Female) |
| `capital-gain` | integer | Capital gains recorded |
| `capital-loss` | integer | Capital losses recorded |
| `hours-per-week` | integer | Average hours worked per week |
| `native-country` | string | Country of origin |
| `income` | string | Target variable: `<=50K` or `>50K` |

---

## Ethical Use Notice

Both datasets contain **sensitive demographic attributes** — including race, sex, and age — that are legally protected characteristics in many jurisdictions. These datasets are provided here solely to support **fairness auditing and bias research**. Users of this repository must agree to the following:

- Do not use these datasets to build or deploy systems that make consequential decisions about individuals.
- Do not treat model outputs derived from these datasets as ground truth for any real-world application.
- Acknowledge the documented limitations and historical biases embedded in both datasets when reporting results.
- Cite the original data publishers (ProPublica and the UCI ML Repository) in any derivative work.

Fairness metrics computed on these datasets are research tools, not compliance guarantees.
