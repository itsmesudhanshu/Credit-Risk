# Credit Risk Scorecard (Home Credit Default Risk)

Predicting the probability that a loan applicant will default (PD), using the Home Credit dataset (307,511 applications). The goal is a bank-style credit scorecard plus a gradient-boosting model, evaluated with industry metrics (Gini, KS, PSI).

## Data
- Source: Kaggle - Home Credit Default Risk
- Main table: `application_train` (307,511 rows, 122 columns)
- Supporting tables: `bureau` (1.7M rows), `previous_application` (1.67M rows), installments, credit card and POS balances
- Target: `TARGET` = 1 if the client had payment difficulties, else 0
- Data is loaded into DuckDB (`credit.duckdb`) and is not committed to git

## Project structure

    Credit-Risk/
    ├── data/          # raw CSV files (gitignored)
    ├── notebooks/     # eda.ipynb
    ├── reports/       # saved charts
    ├── src/           # load_data.py, bureau_check.py
    └── credit.duckdb  # local database (gitignored)


## EDA: first findings
- Overall default rate is **8.07%**, so the classes are imbalanced.
- **EXT_SOURCE_2 is the strongest single signal:** default rate falls from ~15.2% in the lowest quintile to ~3.6% in the highest, about 4x.
- **Default rate falls steadily with age:** 11.5% (20-30) down to 4.9% (60-70).
- **Credit history matters:** applicants with no bureau record default at 10.1% vs 7.7% for those with a record.
- **Employment placeholder:** 55,374 rows (18%) had `DAYS_EMPLOYED = 365243` (mostly pensioners). This group defaults less (5.4% vs 8.7%), so it was flagged (`EMP_ANOM`) instead of dropped.
- Income and loan amount are only weakly related, which motivates ratio features such as credit-to-income.
- Many building-related columns (e.g. `COMMONAREA_AVG`) are ~70% missing.
- Default rate falls with education: ~5.4% (higher education) vs ~8.9% (secondary).
- Rare income types (unemployed, student, businessman, maternity leave; under 25 applicants each) showed extreme rates (0%-40%) that are noise; they were grouped into "Other".
- The DAYS_EMPLOYED placeholder matches pensioners (same ~55k count and 5.4% default rate).
- The DAYS_EMPLOYED value 365243 is a system code for "not employed": a crosstab showed all 55,374 such rows are pensioners (55,352) or unemployed (22). They were kept and flagged (`EMP_ANOM`).
- In the correlation check, the three EXT_SOURCE scores are the features most correlated with default (-0.16 to -0.18), and only weakly correlated with each other, so all three are kept.
- AMT_CREDIT and AMT_GOODS_PRICE are almost identical (0.99); only one will be used in the scorecard to avoid multicollinearity.
- EXT_SOURCE_1 is missing for 56% of applicants and EXT_SOURCE_3 for 20%. Missingness itself is a risk signal: applicants without EXT_SOURCE_3 default at 9.3% vs 7.8%. Missing values are not filled with the mean; they get their own WoE bin in the scorecard, and LightGBM handles them natively.




## Next steps
- Ratio features (credit/income, annuity/income)
- Aggregate bureau and previous application data with SQL
- WoE/IV + logistic regression scorecard
- LightGBM model
- Evaluation: Gini, KS, PSI, calibration
- Expected Loss = PD x LGD x EAD
- SHAP explanations

## Tech stack
Python, pandas, NumPy, DuckDB, SQL, Matplotlib, Seaborn