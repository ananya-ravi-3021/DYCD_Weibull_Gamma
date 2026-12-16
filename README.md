# DYCD time-to-first-payment — Weibull-Gamma model

Models the number of weeks from a DYCD contract's start date to its first City payment,
then turns that into a cash-reserve decision for a nonprofit finance director.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Joins DYCD Contracts with Checkbook NYC spending → `model_table.csv` (one row per contract) |
| `weibull_gamma.py` | The model: survival function, likelihood (weekly interval + right censoring), fitting, planning horizon, expected wait, shortfall |
| `run_analysis.py` | Train FY2021–23 / validate FY2024 / test FY2025–26 (some still unpaid), then refit on FY2020–26; covariate selection, test evaluation, charts and tables |
| `charts.py` | Draws the three charts; called by `run_analysis.py` |
| `model_table.csv` | Ready-made modelling table (so you can skip step 1) |
| `outputs/` | All results from the last run |

## How to run

```
pip install numpy pandas scipy statsmodels matplotlib

# 1) build the modelling table (needs the two raw CSVs)
python prepare_data.py data/dycd_contracts.csv data/checkbook_spending.csv model_table.csv

# 2) fit, validate, test, make outputs
python run_analysis.py model_table.csv outputs
```

Raw data:
- DYCD Contracts — https://data.cityofnewyork.us/d/graj-69em
- Checkbook NYC spending (Data Feeds → Spending → Agency: DYCD, Category: Contracts) — https://www.checkbooknyc.com

## Key modelling choices

- **Join:** Checkbook `Contract ID` = `CT1` + `260` (DYCD agency code) + DYCD `Registration Number`.
- **Outcome:** week of first positive payment, counted from the contract start date.
- **Interval censoring:** a contract paid in week k contributes S(k−1) − S(k).
- **Right censoring:** every contract with no payment found, whatever its start date, is kept and contributes S(k) at the data end date.
- **Registration numbers are repaired** before matching: the DYCD file has lost trailing zeros, so short numbers are padded back to 11 digits. See `prepare_data.py`, part 1.
- **Survival function:** S(t) = (α_i / (α_i + t^c))^γ, where covariates only change alpha: α_i = α / e^{x'β}
  - γ, α = gamma heterogeneity (unobserved differences in payment speed)
  - c = Weibull shape (c > 1 → chance of payment rises the longer a contract has waited)
  - β = covariate effects (positive = paid sooner)

## Covariate sets compared on validation

| Set | Covariates |
|---|---|
| A | program type |
| B | A + July start + already registered at start |
| C | B + returning provider (prior contracting experience) |
| D | C + log contract value + term length |
| E | D + payment-history indicator + log prior average wait (where history exists) |
| F | E + Discretionary × returning interaction |
| G | A + July start |
| H | A + already registered at start |
| I | A + returning provider |
| J | A + log contract value + term length |
| K | A + payment-history indicator + log prior average wait (where history exists) |
| L | I + Discretionary × returning provider |
| M | I + Other × returning provider |
| N | I + Neighborhood Development × returning provider |
| O | I + returning-provider interactions for Discretionary, Neighborhood Development, and Other |
| P | K + payment-history-indicator interactions for Discretionary, Neighborhood Development, and Other |
| Q | I + start fiscal year − 2021 |
| R | Q + year interactions for Discretionary, Summer Youth Employment, Neighborhood Development, and Other |

The set with the highest **validation log-likelihood** is chosen; train AIC/BIC are reported alongside.

Potential Improvement Experiments: 
- Model I (Program + Returning Provider) currently performs best, but overpredicts (see [outputs/test_coverage_by_horizon.png])
- We're investigating what's contributing to overprediction. Each test/investigation has a report:
    1) Investigation: adding (year) and (year x program) covariates.
        - See [year_covars_report](potential_improvements/year_covars_report.md)
    2) Investigation: extending training data to 2019 (from 2021)
        - New best model chosen, model K with a lowered Val LL than the previous best. However, overprediction remains, and in fact, some horizon metrics are worse (for model K, versus previous best model I).
    3)  Investigation: test various validation years and different training splits
        - See  [different_splits_report](potential_improvements/different_splits_report.md)

## Outputs

| File | Contents |
|---|---|
| `results_report.txt` | Everything below in one text report |
| `validation_covariate_selection.csv` | Train LL / AIC / BIC and validation LL per covariate set |
| `fitted_parameters.csv` | c, γ, α and β for the chosen model |
| `test_predictions.csv` | Each FY2025–26 test contract: expected wait, median, 90% horizon, paid within horizon (or not yet known)? |
| `test_calibration_by_program.csv` / `.png` | Predicted vs actual waits by program on the test set |
| `shortfall_table_compass.csv`, `shortfall_table_discretionary.csv` | Reserve weeks → chance of running out → expected shortfall |
| `survival_curves_by_program.png` | S(t) by program |
| `expected_shortfall_curve.png` | Expected shortfall vs weeks of payroll held |

## Things to change

At the top of `run_analysis.py`: fiscal years for train/validation/test, `weekly_payroll`, `reserve_week_options`.
In `build_covariates`: add or remove covariates and covariate sets.
