# Credit Risk Scorecard & PD Model (Home Credit)

End-to-end credit risk project on 307,511 loan applications: SQL feature engineering on 17M+ records, a WoE logistic scorecard scaled to points, a LightGBM challenger, validation (Gini, KS, calibration, PSI), expected loss, SHAP explanations and a FastAPI scoring endpoint.

## Key results (test set, 61,503 applicants)

| Metric | WoE scorecard (18 features) | LightGBM (147 features) |
|---|---|---|
| Gini | **0.493** | **0.540** |
| KS | 37.1% | 41.1% |
| Calibration | Within 1 pt of actual default rate in every decile | Slight drift at the extremes |

- **The riskiest 20% of applicants (score below ~544) contain about half of all defaulters.**
- Default rate falls monotonically across score deciles, **from 25.8% to 1.6%**.
- Expected loss is **3.1% of exposure**; the lowest-scoring 10% of applicants hold 7% of exposure but **27% of expected loss**.
- Train-vs-test PSI is **0.0001** (stable).

## Data

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle). Target `TARGET` = 1 if the client had payment difficulties (8.07% of applications).

| Table | Rows | Used for |
|---|---|---|
| `application_train` | 307,511 | Main application data and target |
| `bureau` | 1,716,428 | Loans at other lenders (credit bureau) |
| `previous_application` | 1,670,214 | Past applications at Home Credit |
| `installments_payments` | 13,605,401 | Every past instalment: due vs paid date and amount |

Raw data is not committed; it is loaded into a local DuckDB database (`credit.duckdb`).

## Project structure

```
Credit-Risk/
├── app/
│   └── main.py              # FastAPI scoring service
├── src/
│   ├── load_data.py         # CSV -> DuckDB
│   ├── bureau_check.py
│   └── woe.py               # fit_woe / apply_woe, shared by notebooks and API
├── notebooks/
│   ├── eda.ipynb            # exploration and charts
│   ├── features.ipynb       # SQL feature aggregation, model table, train/test split
│   ├── scorecard.ipynb      # WoE/IV, logistic scorecard, points scaling
│   ├── lightgbm.ipynb       # LightGBM challenger, feature importance, SHAP
│   └── evaluation.ipynb     # Gini, KS, calibration, PSI, expected loss
├── models/
│   └── scorecard.joblib     # saved scorecard artifact used by the API
├── reports/                 # charts and IV ranking
├── data/                    # raw CSVs and processed parquet files (gitignored)
└── credit.duckdb            # local database (gitignored)
```

## 1. Exploratory analysis

![EDA overview](reports/eda_overview.png)

- **EXT_SOURCE_2** is the strongest single signal: default rate falls from ~15.2% in the lowest quintile to ~3.6% in the highest.
- **Default rate falls with age**: 11.5% (20–30) down to 4.9% (60–70).
- **Placeholder value**: 55,374 rows had `DAYS_EMPLOYED = 365243`. A crosstab showed they are all pensioners (55,352) or unemployed (22), so it is a system code for "not employed", not an error. This group defaults less (5.4% vs 8.7%), so it was **flagged (`EMP_ANOM`) instead of dropped**.
- **Missingness is a signal**: EXT_SOURCE_1 is missing for 56% and EXT_SOURCE_3 for 20% of applicants. Applicants without EXT_SOURCE_3 default at 9.3% vs 7.8%, so missing values were **not mean-filled**; they get their own WoE bin.
- **Rare categories**: some income types (unemployed, student, businessman, maternity leave) showed 0%–40% default rates but had fewer than 25 applicants each; they were grouped into "Other".
- **Ratio features are weak on their own**: median credit-to-income is almost the same for defaulters and non-defaulters (3.25 vs 3.27). A likely reason is selection: the data only contains approved loans.

![Correlation heatmap](reports/corr_heatmap.png)

- AMT_CREDIT and AMT_GOODS_PRICE are almost identical (correlation 0.99); only one is used in the scorecard.

## 2. Feature engineering (SQL in DuckDB)

History tables were aggregated to **one row per customer** with `GROUP BY` and joined to the application data with `LEFT JOIN`, so applicants with no history are kept.

| Source | Features (examples) | Signal |
|---|---|---|
| Bureau | loan count, active/closed count, any overdue, total debt, debt-to-credit ratio, most recent / oldest loan | Default rate is **U-shaped** in active loans: 10.1% (no history), 5.7% (all closed), 13.4% (6+ active) |
| Previous applications | application count, approved/refused count, refused share, credit-to-application ratio | Rises steadily with refusals: 7.1% (never refused) → 13.3% (4+ refusals) |
| Instalments | late-payment share, average and max days late, paid-to-due ratio | 6.8% (never late) → 12.0% (20%+ instalments late) |

Data quality fixes: negative outstanding debt (min −7M) set to 0, missing debt kept as missing; ratios use `NULLIF` to avoid division by zero.

Final model table: **307,511 rows × 152 columns**, split 80/20 with **stratification** (246,008 train / 61,503 test, 8.07% default in both). The test set is used only for final evaluation.

## 3. WoE logistic scorecard

1. **WoE/IV on the training set only**: each feature binned into deciles (plus a "Missing" bin); WoE = ln(%good / %bad), IV = Σ(%good − %bad) × WoE.
   - 150 features: 2 strong, 2 medium, 72 weak, 74 useless, **0 suspicious** (IV > 0.5), so no obvious leakage.
   - **EXT_SOURCE_3** is the strongest (IV 0.331): its default rate falls from 20.0% in the lowest decile to 3.2% in the highest, with a monotonic WoE.
   - About half of the top 25 features by IV are engineered features.
2. **Feature selection**: IV ≥ 0.02, duplicates removed (DAYS_BIRTH, DAYS_EMPLOYED, the lower-IV of AMT_CREDIT/AMT_GOODS_PRICE), high-cardinality ORGANIZATION_TYPE removed, correlated pairs (|r| > 0.7 on WoE values) reduced to the higher-IV feature.
3. **Logistic regression** on WoE values. Every coefficient must be negative (WoE is ln(good/bad) and the model predicts bad). **AGE** took a positive (wrong-sign) coefficient because EXT_SOURCE_1 already captures it, so it was removed; this also keeps a protected attribute out of the score. **Final model: 18 features, all coefficients negative**, intercept −2.44 (≈ the 8% base rate).
4. **Gini 0.504 train / 0.493 test**: no meaningful overfitting.
5. **Points scaling**: 600 points at 50:1 good:bad odds, PDO 20 (every +20 points doubles the odds).
   `score = 487.12 + 28.85 × ln((1 − PD) / PD)`

| Score decile (test) | Default rate |
|---|---|
| 468–531 (lowest) | 25.8% |
| 531–544 | 14.8% |
| 544–553 | 10.4% |
| 553–561 | 8.6% |
| 561–569 | 5.7% |
| 569–576 | 4.8% |
| 576–584 | 3.8% |
| 584–593 | 3.0% |
| 593–605 | 2.2% |
| 605–670 (highest) | 1.6% |

## 4. LightGBM challenger

- All 147 raw features (gender and age excluded for fairness); categorical columns use the training category list for the test set.
- Early stopping on a stratified 10% validation split: best at **340 trees**.
- **Validation Gini 0.539, test Gini 0.540**, about 10% better than the scorecard.
- The scorecard stays the champion for explainability; LightGBM is the challenger benchmark.

![LightGBM feature importance](reports/lgbm_importance.png)

## 5. Evaluation

**KS**: 37.1% (scorecard) and 41.1% (LightGBM), within the usual 30–50% range for retail credit.

**Calibration**: the scorecard's average predicted PD is within 1 percentage point of the observed default rate in every decile. LightGBM ranks better but drifts slightly at the extremes; isotonic or Platt calibration would be added before using its PD for loss estimates.

![Calibration](reports/calibration.png)

**Stability (PSI)**: train vs test PSI = **0.0001** (stable, as expected for a random split). A simulated 15-point score shift gives PSI **0.27**, above the 0.25 threshold where a bank would review the model. In production PSI would be monitored monthly.

| PSI | Interpretation |
|---|---|
| < 0.10 | Stable |
| 0.10 – 0.25 | Monitor |
| > 0.25 | Significant shift: review the model |

## 6. Expected loss

EL = PD × LGD × EAD, with **EAD = loan amount** and **LGD assumed at 45%** (Basel foundation-IRB value for senior unsecured exposures; the dataset has no recovery data).

| Test portfolio | Value |
|---|---|
| Total exposure (EAD) | 36,796 million |
| Expected loss (EL) | 1,149 million (**3.1% of exposure**) |
| Realized-loss proxy (actual defaults × LGD × EAD) | 1,252 million |

- EL is about 8% below the realized-loss proxy, so a margin of conservatism would be added in practice.
- The **lowest-scoring decile holds 7% of exposure but 27% of expected loss**; the bottom 30% holds 57%.
- Exposure rises with score (2,712M in the lowest decile vs 5,242M in the highest): the lender already limits loan size for riskier applicants.

## 7. Explainability (SHAP)

SHAP (TreeExplainer) on LightGBM, on 2,000 test applicants.

![SHAP summary](reports/shap_summary.png)

- **Global**: low EXT_SOURCE scores, a high outstanding-debt ratio and a high share of late instalments push predictions toward default; longer employment pushes away. This matches the EDA.
- **Local**: for the riskiest sampled applicant (PD 73%), the top drivers were very low bureau scores (0.08 and 0.12), 7 active bureau loans and 43% of past applications refused. Six of the top 11 drivers were engineered features. These drivers can serve as adverse-action reasons.

![SHAP waterfall](reports/shap_waterfall.png)

## 8. Scoring API (FastAPI)

The saved artifact (`models/scorecard.joblib`: training WoE maps, logistic model, feature order, score scaling and cutoff) is served as a REST API. Notebooks and API share the same `src/woe.py`, so preprocessing is identical in training and serving.

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check |
| `POST /score` | Body `{"features": {...}}`; returns PD, score and decision (approve if score ≥ 544, else refer) |

Example request:

```json
{
  "features": {
    "EXT_SOURCE_2": 0.25,
    "EXT_SOURCE_3": 0.20,
    "EXT_SOURCE_1": null,
    "INST_LATE_SHARE": 0.30,
    "PREV_REFUSED_SHARE": 0.40,
    "YEARS_EMPLOYED": 1.5,
    "NAME_EDUCATION_TYPE": "Secondary / secondary special"
  }
}
```

| Profile | PD | Score | Decision |
|---|---|---|---|
| Weak (low bureau scores, 30% late instalments, 40% past refusals) | 48.7% | 489 | refer |
| Strong (high bureau scores, no late instalments, 12 years employed) | 1.8% | 602 | approve |

Missing or `null` features fall into the Missing WoE bin; inputs are coerced to numeric so bad types don't crash the service.

## How to run

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt

# 2. Data: download the Kaggle CSVs into data/, then build the DuckDB database
python src/load_data.py

# 3. Run the notebooks in order
#    eda -> features -> scorecard -> lightgbm -> evaluation

# 4. Start the API
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

## Assumptions and limitations

- LGD is a fixed 45% assumption and EAD is the full loan amount; real models would estimate both.
- The data contains approved loans only, so models are trained on a selected population (no reject inference).
- The train/test split is random, not out-of-time, so PSI here only demonstrates the method.
- The currency of amounts is not specified in the dataset.

## Tech stack

Python, SQL (DuckDB), pandas, NumPy, scikit-learn, LightGBM, SHAP, Matplotlib, Seaborn, FastAPI, Uvicorn, joblib

## Author

**Sudhanshu Chouhan**: [LinkedIn](https://www.linkedin.com/in/sudhanshu-chouhan/) · [GitHub](https://github.com/itsmesudhanshu)