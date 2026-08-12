# Predicting County-Level Childhood MMR Vaccination Coverage

A machine learning project analyzing what predicts county-level childhood MMR (measles-mumps-rubella) vaccination coverage across the United States, and whether vaccine-exemption policy is the strongest driver of coverage gaps.

## Background

- U.S. kindergarten MMR coverage has declined from 96.0% to 92.5% over five years, dropping below the 95% herd-immunity threshold, while exemption rates have risen from 2.5% to 3.6%.
- A 1-point drop in MMR coverage is estimated to cause ~17,000 additional measles cases, ~4,000 hospitalizations, and 36 preventable deaths per year.
- Most existing research describes vaccination disparities rather than predicting county-level coverage, and few studies integrate social determinants, healthcare access, political context, and vaccine policy into a single predictive framework.

## Project Context

This was a group project for a Machine Learning course at Cornell University (Summer 2026). Team: Yiming Li, Xiaoyang Gu, Zixin Liu, Shuo Yang, Jingqi Wang.

**My contribution:** I independently developed the project idea and research design, built the full data pipeline (sourcing, merging, and cleaning all datasets below), and designed, implemented, and validated all modeling and analysis in this repository (Random Forest / Histogram Gradient Boosting models, state-grouped cross-validation, SHAP interpretability analysis, and the equity/robustness checks).

## Data

- **Outcome:** CDC SchoolVaxView county-level MMR coverage, 2022–2023 school year
- **Predictors:** American Community Survey (ACS) 5-Year Estimates (SES, insurance, education), Area Health Resources Files (AHRF) (healthcare access, population), County Presidential Election Returns (political context), State Exemption Policy (2023)
- **Final analytic sample:** 2,141 counties across 36 states, merged on county FIPS code

Raw source files (ACS, AHRF, election returns) are excluded from this repo due to size; `modeling_dataset.csv` is the cleaned, merged analytic dataset used for modeling.

## Methods

- **Primary model:** Random Forest, 39 structural predictors (SES, political, healthcare access, policy, county type, rural/urban, population)
- **Robustness model:** Histogram Gradient Boosting, same predictor set, to test whether results depended on the modeling algorithm
- **Benchmark model:** adds 2 lagged-MMR features (41 predictors total) to test how much historical coverage improves prediction
- **Validation:** state-grouped 5-fold cross-validation (counties from the same state never split across train/validation), with hyperparameters selected via state-grouped grid search
- **Metrics:** R², RMSE, MAE
- **Interpretability:** SHAP values to identify and rank influential predictors

## Key Results

- Structural predictors alone generalized poorly to unseen states (out-of-fold **R² = –0.07**, RMSE = 0.077) — confirmed with a second algorithm (Histogram Gradient Boosting), ruling out an algorithm-specific artifact
- Adding historical MMR coverage trends raised performance to **R² = 0.51** (RMSE = 0.052), indicating strong year-over-year persistence in county vaccination coverage
- SHAP analysis identified **racial/ethnic composition (% Black)** as the single strongest predictor, larger than all economic, political, and healthcare-access variables combined; **exemption-policy strictness ranked #2** — partially, not fully, supporting the original hypothesis that policy would dominate
- Equity check: MAE was lowest (not highest) for high-%-Black counties, with no evidence of degraded model accuracy for higher-%-Black communities; elevated error in low-%-Black counties is explained by their greater rurality and sparser population

## Repository Structure

```
Group1_code.ipynb                    # Full analysis: data prep, modeling, SHAP, equity check
modeling_dataset.csv                 # Cleaned, merged analytic dataset (2,141 counties)
descriptive_stats.csv                # Sample descriptive statistics
model_comparison.csv                 # Primary vs. benchmark model performance
model_comparison_rf_vs_gbm.csv       # Random Forest vs. Histogram Gradient Boosting
shap_importance_primary.csv          # SHAP feature importance, primary model
shap_importance_by_domain.csv        # SHAP importance aggregated by predictor domain
equity_subgroup_characteristics.csv  # Subgroup characteristics for equity check
feature_groups.json                  # Predictor-to-domain mapping
figures/                             # Result visualizations
report/Final_Paper.pdf               # Full written report
```

## Tech Stack

Python (pandas, scikit-learn, SHAP)
