# Ethics Statement

## Purpose

Bias Auditor is built for **research and education**. Its purpose is to help researchers, students, and ML practitioners understand how to measure and communicate algorithmic fairness — not to serve as a production deployment system. No component of this tool has been validated for use in consequential decision-making, and none should be treated as such without independent professional review.

---

## Data Use

The COMPAS recidivism dataset and the UCI Adult Income dataset are public domain research datasets released for academic study. Both are widely used in the algorithmic fairness literature and are used here solely to demonstrate fairness auditing methodology. No individuals are tracked, re-identified, or profiled by this tool. The raw data files are excluded from version control and are downloaded locally by each user from their original public sources.

---

## What This Tool Cannot Do

This tool **audits bias; it cannot eliminate it**. Measuring a disparity is not the same as fixing it. Addressing algorithmic bias requires changes upstream: to how data is collected, which features are chosen, how labels are constructed, and what policy decisions the model is intended to support. Threshold tuning and reweighting can shift which fairness criterion is satisfied, but — as the Chouldechova theorem demonstrates — they cannot simultaneously satisfy all criteria when base rates differ between groups. A passing audit score on a held-out test set does not certify that a model is safe or equitable to deploy.

---

## Who Should Use This Tool

This tool is intended for:

- **Researchers** studying algorithmic fairness, bias measurement, or the social impacts of machine learning
- **Students** learning applied ML fairness through worked examples on real datasets
- **ML practitioners** who want to audit a model's fairness properties as part of a broader evaluation process

It is **not** a substitute for legal compliance review, professional ethics assessment, or engagement with affected communities. Anyone considering deploying a model in a high-stakes domain should consult domain experts, ethicists, and legal counsel in addition to running quantitative audits.

---

## Sensitive Attributes

Race and sex are included in this tool as **auditing attributes**, not as model input features for production use. They are present because they are the attributes most likely to be proxied by other variables in the data — features like zip code, prior convictions, and occupation can encode racial and gender disparities even when the protected attribute itself is excluded from the model. Auditing for disparities along these dimensions is therefore necessary to understand what the model has learned, even when the attribute is withheld at training time.

---

## Limitations of Fairness Metrics

All four metrics implemented in this tool — demographic parity, equalized odds, FPR gap, and predictive parity — operationalise different and mutually incompatible intuitions about fairness. Each has known blind spots: demographic parity ignores whether predictions are accurate; equalized odds can mask within-group heterogeneity; predictive parity is silent on error asymmetry. No single metric, and no combination of metrics, fully captures the moral, legal, and social dimensions of fairness. Quantitative audit results should always be interpreted alongside qualitative analysis, domain expertise, and consultation with people who are actually affected by model decisions.

---

## Responsible Use Warning

**Deploying any model on criminal justice, hiring, lending, healthcare, or other high-stakes decisions without a thorough human review process is irresponsible — regardless of what any automated audit tool reports.** Audit tools can surface statistical disparities, but they cannot assess whether a model should be used at all for a given purpose, whether the training data was collected ethically, or whether affected communities have had meaningful input into the decision. This tool is offered in good faith for educational use. The authors accept no responsibility for harm arising from its misuse.
