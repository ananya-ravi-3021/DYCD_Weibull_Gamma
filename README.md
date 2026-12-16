# DYCD time-to-first-payment: Weibull-Gamma model

Models the number of weeks from a DYCD contract's start date to its first City payment,
then turns that into a cash-reserve decision for a nonprofit finance director.

## Background / Motivation
[Nonprofit, Nonpayment: An Analysis of Payment Delays for the City’s Human Service Contractors](https://comptroller.nyc.gov/reports/nonprofit-nonpayment/)

NYC has contracts with various nonprofits ("providers"). The provider begins offering services when their contracts starts, but they might not recieve their first payment from the city until (much) later, due to the "long and complex" administrative system. At 5 out of 7 agencies reviewed in 2024, first payment took "**over a year**" from the contract's official start date. We focus on one of those 5 agencies: the Department of Youth and Community Development (DYCD).

These delays force nonprofits to "take on debt, consider layoffs, and scale back services in the face of mounting financial issues". Our goal is to equip nonprofit directors with payment predictions that let them make better-informed planning decisions, around cash reserve, hiring, capital expenditure, etc.

We built a model that a nonprofit director can use to understand what payment delays they are likely to face. It predicts time-to-first-payment for a new contract, based on payment-timing data from similar historical contracts.

## Repo Files

| File | What it does |
|---|---|
| `prepare_data.py` | Joins DYCD Contracts with Checkbook NYC spending → `model_table.csv` |
| `weibull_gamma.py` | The model: survival function, likelihood (weekly interval + right censoring), fitting, planning horizon, expected wait, shortfall |
| `run_analysis.py` | By default, trains on FY2021–23, selects covariates using FY2024, tests on FY2025–26 (some still unpaid), then refits on FY2020–26 for planning charts and tables. |
| `charts.py` | Draws the three charts, called by `run_analysis.py` |
| `model_table.csv` | The full contract data (one row per contract), generated via `prepare_data.py`
| `outputs/` | All results from the last run. <br> Subdirs (`outputs/test-*`) show results of test experiements we did while trying out different variations of the model |

## How to run

```bash
# dependencies
pip install numpy pandas scipy statsmodels matplotlib

# fit, validate, test, generate outputs
python run_analysis.py model_table.csv outputs
```

## Interactive payroll reserve planner
This basic site simulates how the chosen model would be used, from the Nonprofit Director's POV.

1. Open `planner.html` in your browser
2. Fill out the necessary information about the nonprofit (covariate information)
3. Enter the contract start date and weekly payroll

<img src="docs/planner.png" width="650" alt="DYCD payroll reserve planner showing a 9-week reserve of $180,000 for a returning COMPASS provider">

The planner uses the fitted parameters from `Model I` and assumes the contract is still unpaid today. It planner automatically calculates:
- Estimated time remaining until first payment
- Estimated payroll reserves needed at the 50% and 90% payment horizons


## Implementation

### Preprocessing
The two raw data tables were pulled from:
- [DYCD Contracts](https://data.cityofnewyork.us/d/graj-69em)
- [Checkbook NYC spending](https://www.checkbooknyc.com) (Data Feeds → Spending → Agency: DYCD, Category: Contracts)

And joined to generate `model_table.csv`:
```bash
python prepare_data.py data/dycd_contracts.csv data/checkbook_spending.csv model_table.csv
```

How it works:
- The code strips the `CT1260` prefix from Checkbook's `Contract ID`, leaving the registration number that matches DYCD Contracts.
- Then it left-joins on `registration_number`, keeping every registered DYCD contract and attaching its earliest positive payment date, if there is one. Contracts without a matching payment are kept and treated as right-censored.



### Key modeling choices

- **Outcome:** We measure time to first positive
  payment in weeks from the contract start date, since payroll is a major
  expense for nonprofits and is often planned in weekly increments.
- Thus, we use **interval censoring** to incorporate the outcome into our likelihood. A payment observed in week `k` contributes `S(k−1) − S(k)` to the likelihood.
- **Right censoring:** Every contract without a matching payment on the join contributes `S(k)` at the observation cutoff.
  - Our underlying assumption here, then, is that the data is correct in describing which payments are still waiting. In reality, it's possible that missing or unreported records could
    cause paid contracts to be treated as unpaid, potentially biasing estimated
    wait times upward.
- **Survival function:** `S(t) = (α_i / (α_i + t^c))^γ`, where covariates only change alpha: `α_i = α / e^{x'β}`
  - `γ, α` = gamma heterogeneity (unobserved differences in payment speed)
  - `c` = Weibull shape (`c > 1` → chance of payment rises the longer a contract has waited)
  - `β` = covariate effects (positive = paid sooner)

### Covariate sets compared on validation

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

### Outputs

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


### Testing / Evaluation

We first trained Weibull-Gamma (WG) models A–P on FY2021–23. **Model I** (program and returning provider) had the highest FY2024 validation log-likelihood (LL), but it overestimated waits:

![Model I test coverage by program at the 50%, 75%, and 90% payment horizons](outputs/test_coverage_by_horizon.png)

We tried four ways to improve the model's predictions:

- **Account for changes over time.** We added [a start-year trend (Q) and a separate trend for each program (R)](potential_improvements/year_covars_report.md). Neither improved validation or test LL, so Model I remained the winner on the original split.
- **Train on more contracts.** Extending training back to FY2019 improved validation LL. But the new winner, Model K, was further from the 50% and 75% coverage targets than Model I (overpredicting slightly more).
- **Vary the validation year.** In our [chronological splits experiment](potential_improvements/different_splits_report.md), we trained from FY2019 and found a different winner each year. Model E won on FY2025 both there and in the FY2021–24 training run shown below. Its LL values aren't directly comparable with the other columns because the validation and test sets changed.
- **Try a regular Weibull.** Model D had the highest FY2024 validation LL among the regular Weibull runs. On the same split as WG Model K, it improved test LL but moved further from all three coverage targets.

| | 1. Original split | 2. Longer training window | 3. Later validation year | 4. Regular Weibull |
|---|---|---|---|---|
| Model | [WG: Model I](outputs/test-year-covariate/results_report.txt) | [WG: Model K](outputs/test-training-from-2019/results_report.txt) | [WG: Model E](outputs/test-training-through-2024/results_report.txt) | [Weibull: Model D](outputs/test-weibull-training-from-2019/results_report.txt) |
| Covariates | Program, returning provider | Program, payment-history indicator, log prior average wait | Model D covariates + payment-history indicator, log prior average wait | Program, July start, registered at start, returning provider, log contract value, term length |
| Training | FY2021–23 | FY2019–23 | FY2021–24 | FY2019–23 |
| Validation | FY2024 | FY2024 | FY2025 | FY2024 |
| Validation LL | −6,914.3 | −6,609.1 | −1,613.3 | −6,643.3 |
| Test | FY2025–26 | FY2025–26 | FY2026 | FY2025–26 |
| Test LL | −3,032.2 | −2,855.0 | −1,107.6 | −2,819.2 |
| 50% horizon coverage (test) | 72.4% | 79.5% | 85.3–85.6% | 86.1–86.2% |
| 75% horizon coverage (test) | 91.1–92.0% | 93.0–93.9% | 96.0–96.3% | 94.4–95.2% |
| 90% horizon coverage (test) | 96.7–97.5% | 96.6–97.4% | 99.1–99.4% | 97.5–98.8% |

#### Preferred Model: `Model I`
Given our primary objective of payroll reserve planning, we prioritize horizon calibration. Although Model K achieved a higher log-likelihood, Model I's coverage was closer to the 50% and 75% targets, with nearly identical coverage at the 90% horizon. We therefore prefer Model I for our application, while acknowledging that it still overestimates payment delays overall.
