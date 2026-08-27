# Credit Risk Scoring for Loan Approval

A default-risk model for consumer loan approval, built end to end: feature
engineering across three relational tables, a leakage-safe preprocessing
pipeline, model comparison under severe class imbalance, and a threshold
policy that turns a probability into an approve / review / decline decision.

Final-term project for **Data Mining and Knowledge Discovery**, Ton Duc Thang
University (Sep 2025 – Jan 2026). Supervisor: Dr. Hoang Anh.
Team of 5; my role: **team lead, modeler and data engineer**.

---

## Problem

A lender approving consumer loans has to decide, at application time, whether
an applicant will default. Getting it wrong is expensive in both directions:
approving a defaulter creates bad debt, rejecting a good applicant loses
revenue and goodwill.

The business framing follows FE Credit's approval workflow; the data is the
public **Home Credit Default Risk** dataset from Kaggle, which mirrors the same
consumer-lending setting.

**Task:** supervised binary classification at loan-application level.
**Target:** `TARGET` — 1 = default, 0 = repaid. Base rate ≈ **8%**.
**Constraint:** the model must be interpretable enough for credit-risk
governance, so a black box that cannot be explained to a regulator is not an
acceptable answer.

---

## Data

Three tables from Home Credit, joined on `SK_ID_CURR`:

| File | Grain | Role |
|---|---|---|
| `application_train.csv` | one row per application | core table, holds `TARGET` |
| `bureau.csv` | one row per external credit line | credit history at other institutions |
| `previous_application.csv` | one row per past application | history with Home Credit, including rejections |

`bureau` and `previous_application` are aggregated to customer level before the
join, so the modelling table stays one row per application.

Features are organised around the **3C credit framework** used by real lenders:

- **Capacity** — income, credit amount, annuity, debt-to-credit and credit-to-income ratios
- **Character** — age, employment tenure, education, family structure, prior approval rate
- **Conditions** — external credit scores (`EXT_SOURCE_*`), contract type, channel

---

## Method

### Exploratory analysis (`src/EDA.ipynb`)

- Target distribution: ~8% positives, severe imbalance — this drives every later metric choice
- Missingness: features at ≥40% missing are flagged and handled explicitly rather than silently imputed
- **Sentinel values**: `DAYS_EMPLOYED` uses `365243` as a "not employed" code. Left alone it becomes an
  employment tenure of about 1,000 years and poisons every ratio derived from it. It is converted to
  `NaN` *before* any arithmetic
- Outlier and skew analysis on `AMT_CREDIT`
- Correlation and multicollinearity screening across the numeric feature set
- Rare-level analysis on categorical features

### Preprocessing (`src/models.ipynb`, `src/pipeline.puml`)

A single `ColumnTransformer` holds the whole transformation so that nothing
leaks from validation or test into training:

| Stage | Numeric | Categorical |
|---|---|---|
| Impute | median | most frequent |
| Rare levels | — | levels under 1% folded into `Other` |
| Encode | — | one-hot, `handle_unknown='ignore'` |
| Scale | z-score | — |

Every parameter — medians, modes, the rare-level list, scaler statistics — is
fit on the training split **only**, then applied unchanged to validation and
test.

Ratio features are range-checked and clipped where the raw division produces
implausible values (`BUREAU_DEBT_TO_CREDIT_RATIO` is capped to `[0, 2]`).

### Models and evaluation

Stratified split: 80/20 into train+validation and test, then 80/20 again inside
train+validation. All three candidates use `class_weight='balanced'` and a
fixed `random_state`, and share one feature schema so the comparison is fair.

| Model | Why it is in the comparison |
|---|---|
| Logistic Regression | interpretable baseline; coefficients are directly explainable |
| Decision Tree | non-linear, extracts if-then rules |
| Random Forest | ensemble, reduces the single tree's overfitting |

**Metric choice matters here.** With an 8% base rate, accuracy is useless —
predicting "no default" for everyone scores 92%. The primary metric is
**PR-AUC**, with ROC-AUC, F1 at the operating threshold, and Recall@10%
(what share of defaults is caught if only the riskiest 10% of files can be
reviewed by hand) reported alongside.

The operating threshold τ is tuned on the **validation** split by maximising
F1 for the positive class, then **held fixed** when reporting test performance.

---

## Results

| Model | τ* | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1@τ* | Test Recall@10% |
|---|---|---|---|---|---|---|
| **Random Forest** | 0.559 | 0.1813 | **0.1945** | **0.7175** | **0.2667** | **0.2343** |
| Logistic Regression | 0.604 | 0.1730 | 0.1828 | 0.7070 | 0.2507 | 0.2156 |
| Decision Tree | 0.579 | 0.1570 | 0.1718 | 0.6867 | 0.2424 | 0.2049 |

PR-AUC of 0.195 against an 8% base rate is roughly a 2.4× lift over random
ranking. At τ = 0.559 the model catches about **42%** of true defaults.

### What drives the prediction

Random Forest feature importance (mean decrease in Gini):

1. `EXT_SOURCE_3` — external credit score, importance > 0.2, more than double any other feature
2. `EMP_YEARS` (~0.089) and `AGE_YEARS` (~0.086) — stability of work and life
3. Engineered ratios — `BUREAU_DEBT_TO_CREDIT_RATIO`, `CREDIT_TO_INCOME`, `PREV_APPROVAL_RATE` all
   reach the top 10, which is the evidence that the feature engineering earned its place

### From score to policy

A single cutoff throws away the information that the model is least certain
near its own threshold. The recommended policy is a three-way band:

| Band | Score | Action |
|---|---|---|
| Green | `p < 0.45` | auto-approve — frees underwriter capacity, shortens turnaround |
| Grey | `0.45 ≤ p < 0.66` | manual review — the region where the model errs most |
| Red | `p ≥ 0.66` | auto-decline, or approve only with guarantor / collateral / loan insurance |

---

## Limitations

- Hyperparameters are left near defaults; this measures the algorithms, not their tuned ceilings
- Class imbalance is handled with `class_weight='balanced'` only — SMOTE-NC, which handles the
  one-hot categorical columns properly, is the natural next experiment
- Gradient boosting is not in the comparison and would likely raise the ceiling
- The three-way band boundaries are set by a symmetric margin around τ, not by an expected-cost model

---

## Running it

```bash
git clone https://github.com/tandat-dao/credit-risk-scoring.git
cd credit-risk-scoring
pip install -r requirements.txt
```

The dataset is not in this repository — it is ~700 MB and belongs to Kaggle.
Download it from
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
and place these three files in `data/`:

```
data/application_train.csv
data/bureau.csv
data/previous_application.csv
```

Then run `src/EDA.ipynb` followed by `src/models.ipynb`.

---

## Layout

```
├── src/
│   ├── EDA.ipynb        exploratory analysis
│   ├── models.ipynb     features, pipeline, training, evaluation
│   └── pipeline.puml    UML of the preprocessing pipeline
├── docs/
│   └── report.pdf       full report (Vietnamese, 36 pages)
├── data/                dataset goes here — gitignored
└── requirements.txt
```
