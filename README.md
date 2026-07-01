# The Transparency Tax: Credit Scoring as a Human Decision System

> *"A model whose decisions cannot be explained to applicants, relationship managers,
> or regulators cannot satisfy its governance obligations — regardless of its predictive
> performance."*

---

## Why this project exists

Credit scoring is the bread and butter of data analytics in banking. But it is easy to
treat it as a pure statistics problem — tune the model, maximise AUC, ship it — and
miss what is actually at stake.

A credit score is a **decision point that shapes human lives.** An approval opens access
to housing, education, or a small business. A rejection, delivered by an algorithm in
milliseconds, can push someone toward a loan shark charging 200% interest. In
Indonesia, where only 33% of the population has access to formal financial services,
that millisecond carries enormous weight for the 180 million people on the wrong side
of it.

This project takes credit scoring seriously as a human decision system. That means
asking not just *"which model is most accurate?"* but *"which model can be
deployed — explained, audited, and trusted — in a regulated lending environment?"*
Those are different questions, and the answers pull in different directions.

---

## The core finding

Most credit-scoring projects compare models and declare a winner. This one does
something more useful: it measures the **cost of transparency**.

Two scorecards were built on 100,000 real credit applications:

- **Application scorecard** — only information available at the point of application
  (demographics, account history). This is what a lender knows about a *fresh*
  applicant, including the 67% of Indonesians with no formal credit history.
- **Behavioural scorecard** — adds payment history, spending patterns, and credit
  utilisation, available only once a lending relationship already exists.

All four models were trained, tuned (via cross-validated `RandomizedSearchCV`), and
evaluated on a held-out test set of 20,000 records. The gap between the two scorecards
tells the real story:

| Model | Application scorecard | Behavioural scorecard | Gap |
|---|:---:|:---:|:---:|
| **Logistic Regression** (transparent) | 0.4473 | 0.6440 | **+0.197** |
| **Decision Tree** | 0.6115 | 0.7138 | +0.102 |
| **Random Forest** | 0.6988 | 0.7621 | +0.063 |
| **XGBoost** (opaque) | 0.7594 | 0.7915 | **+0.032** |

*Metric: accuracy on 20,000 held-out records. Macro-F1 and AUC in notebook.*

The conventional reading is *"behavioural data improves accuracy."* The more
interesting reading is what happens within each model:

- **XGBoost already recovers most available signal from demographics alone**, through
  non-linear interactions a logistic regression cannot represent. Adding behavioural
  data barely moves it (+0.032).
- **Logistic regression is not a weak model — it is a starved one.** On demographics
  alone it scores 0.45. Give it behavioural data and it reaches 0.64. The gap (+0.197)
  is not a weakness of the algorithm; it is the cost of using a transparent model when
  the most predictive variables come from a relationship you do not yet have.

This reframes the problem of scoring a **fresh applicant** — exactly the 67% of
Indonesians who have no credit history — as a fork with two honest paths:

**Path 1 — Keep the transparent model, enrich the data.** A logistic regression fed
alternative data (e-commerce purchase history, bill payments, mobility patterns) can be
viable *and* explainable. This is the non-conventional credit scoring route, used by
Ant Group's Sesame Credit, Upstart, and Grab Financial across Southeast Asia. The cost
is data acquisition, privacy risk, and the real danger that alternative variables proxy
sensitive attributes (ethnicity, religion, location) in ways that replicate the
exclusion they were meant to solve.

**Path 2 — Keep the accurate model, add interpretability afterwards.** XGBoost already
reaches 0.76 on demographics without any behavioural data. But transparency must be
rebuilt as a separate layer — and that layer has its own costs, developed honestly in
the SHAP section below.

---

## What this notebook contains

### Data & cleaning
- **Dataset:** [Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification)
  — 100,000 records, 27 named features, multiclass target (Poor / Standard / Good)
- The dataset is intentionally dirty: numbers stored as strings with trailing
  underscores, garbage tokens (`_______`, `!@9#%8`), negative ages, outlier account
  counts, and credit history encoded as `"22 Years and 1 Months"`. The cleaning
  pipeline handles all of it defensively, reducing 28 raw columns to 23 clean,
  fully-imputed features with zero remaining missing values.

### Dual scorecard design

Features are split into two pools reflecting what a lender actually knows at each stage:

| Scorecard | Features available | When it applies |
|---|---|---|
| Application | Demographics, account types, loan count (5 features) | First-time applicant |
| Behavioural | All of the above + payment delays, utilisation, spending patterns (45 features after encoding) | Existing customer |

### Model comparison & tuning

Four models trained on both scorecards, each tuned via `RandomizedSearchCV` (5-fold
cross-validation on macro-F1, which penalises class imbalance fairly):

| Model | Explainability | Application macro-F1 | Behaviour macro-F1 |
|---|---|:---:|:---:|
| **Logistic Regression** | ✅ High — regulatory baseline | 0.4484 | 0.6368 |
| **Decision Tree** | ✅ Medium — human-readable rules | 0.5655 | 0.6916 |
| **Random Forest** | ⚠️ Low | 0.6558 | 0.7452 |
| **XGBoost** | ⚠️ Low | 0.7407 | 0.7793 |

### Feature interpretation
- **Information Value (IV)** in one-vs-rest (Poor vs rest) framing, mapped to the
  **5Cs credit framework** (Character, Capacity, Capital, Collateral, Condition)
- Top application features by IV: `Num_Bank_Accounts` (0.52), `Annual_Income` (0.20),
  `Monthly_Inhand_Salary` (0.16), `Age` (0.09)
- Top behavioural features by IV: `Outstanding_Debt` (1.04), `Interest_Rate` (0.89),
  `Num_Credit_Inquiries` (0.76), `Delay_from_due_date` (0.72)
- **WOE (Weight of Evidence)** encoding — the credit-industry standard that makes
  logistic regression coefficients directly readable by a credit analyst

### SHAP analysis — and its limits

SHAP waterfall plots show the features that drove individual decisions for both
scorecards. But this section does not stop at showing the plots. It demonstrates three
concrete ways SHAP explanation is **not** the same as model transparency:

1. **Inconsistency:** The same feature (e.g., number of bank accounts) pushes one
   applicant toward *Poor* and another away from it, because XGBoost's response
   depends on everything else at once. A relationship officer cannot state a rule —
   only read a different story for each person.
2. **Actionability failure:** When SHAP flags that bank accounts are hurting an
   applicant, the intuitive advice is to close some. Doing so actually *worsened* the
   score, because the risk came from accounts interacting with age, not from accounts
   alone. The explanation was right about the symptom and wrong about the cure.
3. **Auditability gap:** A SHAP explanation can satisfy an individual applicant's right
   to a reason. An auditor cannot take a set of individual explanations and determine
   whether the model discriminates against a protected group. Local explainability is
   not a substitute for systemic transparency.

---

## The regulatory context

In Indonesia, the **OJK (Otoritas Jasa Keuangan)** requires that credit decisions be
explainable to applicants and auditable by regulators. A model that cannot explain *why*
an applicant was rejected fails its governance obligations regardless of predictive
performance.

This is not a theoretical constraint. It determines which models can actually be
deployed — which is why logistic regression remains the industry standard in Indonesian
banking despite the existence of more accurate alternatives, and why the accuracy gap
quantified above is the real cost a bank faces when it chooses to be accountable.

---

## Stack

```
Python 3.10+
pandas · numpy · scikit-learn · xgboost · shap · scipy · matplotlib
```

---

## Running the notebook

1. Download `train.csv` from the
   [Kaggle dataset page](https://www.kaggle.com/datasets/parisrohan/credit-score-classification)
2. Place it in the same directory as `credit_scoring_main_notebook.ipynb`
3. Run all cells top to bottom

> **Runtime note:** RandomizedSearchCV on 80,000 rows with 4 models takes
> approximately 10–15 minutes end-to-end. Set `n_iter` lower in the search cells
> to iterate faster during development.

---

## Further reading

The non-conventional credit scoring path (Path 1) and the regulatory framing draw on
a companion essay: *The Case for Non-Conventional Credit Scoring*, which analyses
variable selection, OJK compliance, privacy risk, and model retirement policy for
Indonesian unsecured lending. Available in the writing portfolio.

---

## Author

**Evellyn Verity Mesak**  
Senior Data & Analytics Professional — Banking & Fintech  
8+ years in Indonesian banking (Maybank Indonesia, Bank Shinhan Indonesia, Bank Ganesha)  
Master of Applied Data Analytics, Australian National University (2026)

[LinkedIn](https://www.linkedin.com/in/evellyn-verity-mesak-448703b5/) ·
[GitHub](https://github.com/evellynverity)
