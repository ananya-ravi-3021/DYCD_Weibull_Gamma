import sys
import os
import json
import numpy as np
import pandas as pd
import weibull_gamma
import charts

# data file to load
model_table_path = sys.argv[1] if len(sys.argv) > 1 else "model_table.csv"

# where results are saved
output_folder = sys.argv[2] if len(sys.argv) > 2 else "outputs"
os.makedirs(output_folder, exist_ok=True)

training_fiscal_years = [2021, 2022, 2023]
validation_fiscal_year = 2024

# some still unpaid (right-censored)
testing_fiscal_years = [2025, 2026]  

# refit the chosen model on all of FY2020-FY2026 for planning outputs
final_fiscal_years = list(range(2020, 2027))

# Assumptions for the shortfall table: weekly payroll is 20000 a week
weekly_payroll = 20_000

# The reserve sizes to compare in weeks of payroll
reserve_week_options = [13, 26, 39, 52, 78, 104, 156]


# 1) Load data and split by fiscal year of contract start

model_table = pd.read_csv(model_table_path, parse_dates=["term_start_date", "first_payment_date"])

training_rows = model_table[model_table["start_fiscal_year"].isin(training_fiscal_years)].reset_index(drop=True)
validation_rows = model_table[model_table["start_fiscal_year"] == validation_fiscal_year].reset_index(drop=True)
testing_rows = model_table[model_table["start_fiscal_year"].isin(testing_fiscal_years)].reset_index(drop=True)
final_rows = model_table[model_table["start_fiscal_year"].isin(final_fiscal_years)].reset_index(drop=True)

# FY 2021-2023
training_label = f"FY{training_fiscal_years[0]}-FY{training_fiscal_years[-1]}"

# FY 2025-2026
testing_label = f"FY{testing_fiscal_years[0]}-FY{testing_fiscal_years[-1]}"

# FY 2026
final_label = f"FY{final_fiscal_years[0]}-FY{final_fiscal_years[-1]}"

# median contract value
median_log_amount = training_rows["log_amount"].median()

# median past wait time among providers with payment history
median_prior_wait = max(training_rows["prior_mean_wait_weeks"].median(), 1.0)

# 2) Covariate builder (all centred so the baseline is a typical COMPASS, median-size, 1-year, new-provider contract)

def build_covariates(contract_rows, covariate_set_name):

    # programs become binary values, classified as 1/0
    program_discretionary = (contract_rows["program_group"] == "Discretionary").astype(float)
    program_summer_youth = (contract_rows["program_group"] == "Summer Youth Employment").astype(float)
    program_neighborhood = (contract_rows["program_group"] == "Neighborhood Development").astype(float)
    program_other = (contract_rows["program_group"] == "Other").astype(float)

    # uses log to prevent huge contracts from drowning out
    # subtracted by median log amount -> purely a reference point
    log_amount_centred = contract_rows["log_amount"] - median_log_amount

    # contract length in years (reference is 0)
    term_length_centred = contract_rows["term_length_years"] - 1
    returning_provider = contract_rows["returning_provider"].astype(float)
    has_history = contract_rows["has_payment_history"].astype(float)
    prior_wait_filled = contract_rows["prior_mean_wait_weeks"].fillna(median_prior_wait).clip(lower=1)

    # log of past wait - log of typical past wait, multiplied by has_history (binary field)
    log_prior_wait_centred = (np.log(prior_wait_filled) - np.log(median_prior_wait)) * has_history

    july_start = contract_rows["july_start"].astype(float)
    registered_at_start = contract_rows["registered_at_start"].astype(float)

    all_columns = {
        "Discretionary": program_discretionary,
        "Summer Youth Employment": program_summer_youth,
        "Neighborhood Development": program_neighborhood,
        "Other program": program_other,
        "July start": july_start,
        "registered at start": registered_at_start,
        "returning provider": returning_provider,
        "log contract value": log_amount_centred,
        "term length (years - 1)": term_length_centred,
        "has payment history": has_history,
        "log prior wait (history)": log_prior_wait_centred,
        "Discretionary x returning": program_discretionary * returning_provider,
    }

    # tests six specific combinations that build on each other
    program_columns = ["Discretionary", "Summer Youth Employment", "Neighborhood Development", "Other program"]
    set_b_columns = program_columns + ["July start", "registered at start"]
    set_c_columns = set_b_columns + ["returning provider"]
    set_d_columns = set_c_columns + ["log contract value", "term length (years - 1)"]
    set_e_columns = set_d_columns + ["has payment history", "log prior wait (history)"]
    set_f_columns = set_e_columns + ["Discretionary x returning"]
    
    covariate_sets = {
        "A: program": program_columns,
        "B: + July start, registered at start": set_b_columns,
        "C: + returning provider": set_c_columns,
        "D: + value, length": set_d_columns,
        "E: + payment history": set_e_columns,
        "F: + interaction": set_f_columns,
    }

    chosen_column_names = covariate_sets[covariate_set_name]
    covariate_table = pd.DataFrame({name: all_columns[name] for name in chosen_column_names})
    return covariate_table

covariate_set_names = ["A: program", "B: + July start, registered at start", "C: + returning provider", "D: + value, length", "E: + payment history", "F: + interaction"]

# 3) Validation: fit each covariate set on the training years, score log-likelihood on the validation year

validation_results = []
fitted_models = {}
for covariate_set_name in covariate_set_names:

    # build covariates from the training data
    training_covariates = build_covariates(training_rows, covariate_set_name).values

    # calculates the log-likelihood for the training covariates
    model_fit = weibull_gamma.fit(training_rows["week_number"].values, training_rows["paid"].values, training_covariates)
    
    # build covariates from the validation data
    validation_covariates = build_covariates(validation_rows, covariate_set_name).values

    # calculates the log-likelihood for the validation covariates
    # one closest to 0 wins
    validation_log_likelihood = weibull_gamma.log_likelihood(
        model_fit.params, validation_rows["week_number"].values, validation_rows["paid"].values, validation_covariates
    )
    fitted_models[covariate_set_name] = model_fit

    validation_results.append({
        "covariate_set": covariate_set_name,
        "parameters": len(model_fit.params),
        "train_log_likelihood": round(model_fit.llf, 1),
        "train_AIC": round(model_fit.aic, 1),
        "train_BIC": round(model_fit.bic, 1),
        "validation_log_likelihood": round(validation_log_likelihood, 1),
        "converged": model_fit.mle_retvals["converged"],
    })
validation_table = pd.DataFrame(validation_results)
validation_table.to_csv(os.path.join(output_folder, "validation_covariate_selection.csv"), index=False)

chosen_set_name = validation_table.loc[validation_table["validation_log_likelihood"].idxmax(), "covariate_set"]
chosen_fit = fitted_models[chosen_set_name]
chosen_parameters = chosen_fit.params
chosen_covariate_names = list(build_covariates(training_rows, chosen_set_name).columns)

# 4) Test on the held-out recent years: expected wait, median, 90% horizon, coverage

testing_covariates = build_covariates(testing_rows, chosen_set_name).values

testing_rows["expected_wait_weeks"] = [weibull_gamma.expected_wait_weeks(chosen_parameters, row) for row in testing_covariates]

# how many weeks you need to wait for there to be a 50% chance first payment has arrived 
testing_rows["median_wait_weeks"] = [weibull_gamma.planning_horizon_weeks(0.50, chosen_parameters, row) for row in testing_covariates]

# how many weeks you need to wait for there to be a 75% chance first payment has arrived 
testing_rows["horizon_75_weeks"] = [weibull_gamma.planning_horizon_weeks(0.75, chosen_parameters, row) for row in testing_covariates]

# how many weeks you need to wait for there to be a 90% chance first payment has arrived 
testing_rows["horizon_90_weeks"] = [weibull_gamma.planning_horizon_weeks(0.90, chosen_parameters, row) for row in testing_covariates]

# HOW WELL IT DID AGAINST THE HORIZONS - tests whether the model's horizon is really a valid horizon
# true when the contract was paid, and in a week no later than 90% horizon
testing_rows["paid_within_horizon"] = (testing_rows["paid"] == 1) & (testing_rows["week_number"] <= testing_rows["horizon_90_weeks"])

# horizon outcome unknown -> contract is still unpaid, but the data ends before its 90%
testing_rows["horizon_outcome_unknown"] = (testing_rows["paid"] == 0) & (testing_rows["week_number"] < testing_rows["horizon_90_weeks"])

# either of the above 2 are true
testing_rows["paid_within_horizon_or_unknown"] = testing_rows["paid_within_horizon"] | testing_rows["horizon_outcome_unknown"]

# hits
test_coverage_low = testing_rows["paid_within_horizon"].mean()

# hits + unknowns
test_coverage_high = testing_rows["paid_within_horizon_or_unknown"].mean()

# TEST LOG_LIKELIHOOD

test_log_likelihood = weibull_gamma.log_likelihood(
    chosen_parameters, testing_rows["week_number"].values, testing_rows["paid"].values, testing_covariates
)

testing_rows.to_csv(os.path.join(output_folder, "test_predictions.csv"), index=False)

calibration_by_program = testing_rows.groupby("program_group").agg(
    contracts=("week_number", "size"),
    still_unpaid=("paid", lambda paid_values: int((paid_values == 0).sum())),
    actual_median_weeks=("week_number", "median"),
    predicted_median_weeks=("median_wait_weeks", "median"),
    actual_mean_weeks=("week_number", "mean"),
    predicted_expected_weeks=("expected_wait_weeks", "mean"),
    predicted_horizon_75_weeks=("horizon_75_weeks", "median"),
    predicted_horizon_90_weeks=("horizon_90_weeks", "median"),
    coverage_low=("paid_within_horizon", "mean"),
    coverage_high=("paid_within_horizon_or_unknown", "mean"),
).round(2)
calibration_by_program.to_csv(os.path.join(output_folder, "test_calibration_by_program.csv"))

# 4b) Refit the chosen covariate set on all years (FY2020-FY2026, censoring handled by the likelihood) for planning outputs

final_covariates = build_covariates(final_rows, chosen_set_name).values
final_fit = weibull_gamma.fit(final_rows["week_number"].values, final_rows["paid"].values, final_covariates)
final_parameters = final_fit.params
fitted_c, fitted_gamma, fitted_alpha = np.exp(final_parameters[0:3])

parameter_rows = [
    {"parameter": "c (Weibull shape)", "estimate": fitted_c},
    {"parameter": "gamma (gamma shape)", "estimate": fitted_gamma},
    {"parameter": "alpha (gamma scale)", "estimate": fitted_alpha},
]
for covariate_name, coefficient_value in zip(chosen_covariate_names, final_parameters[3:]):
    parameter_rows.append({"parameter": f"beta: {covariate_name}", "estimate": coefficient_value})
parameter_table = pd.DataFrame(parameter_rows)
parameter_table["estimate"] = parameter_table["estimate"].round(4)
parameter_table.to_csv(os.path.join(output_folder, "fitted_parameters.csv"), index=False)

# 5) Shortfall tables for example contracts (from the all-years refit)

example_contracts = pd.DataFrame({
    "example_name": ["COMPASS, returning, 2-year", "Discretionary, returning, 1-year"],
    "program_group": ["COMPASS", "Discretionary"],
    "log_amount": [median_log_amount, median_log_amount],
    "term_length_years": [2.0, 1.0],
    "july_start": [1, 1],
    "registered_at_start": [0, 0],
    "returning_provider": [1, 1],
    "has_payment_history": [1, 1],
    "prior_mean_wait_weeks": [median_prior_wait, median_prior_wait],
})
example_covariates = build_covariates(example_contracts, chosen_set_name).values
example_summaries = []
for example_index, example_name in enumerate(example_contracts["example_name"]):
    covariate_row = example_covariates[example_index]
    example_shortfall = pd.DataFrame(weibull_gamma.shortfall_table(final_parameters, covariate_row, weekly_payroll, reserve_week_options))
    file_stub = example_name.split(",")[0].lower()
    example_shortfall.to_csv(os.path.join(output_folder, f"shortfall_table_{file_stub}.csv"), index=False)
    example_summaries.append({
        "example": example_name,
        "expected_wait_weeks": round(weibull_gamma.expected_wait_weeks(final_parameters, covariate_row), 1),
        "median_wait_weeks": weibull_gamma.planning_horizon_weeks(0.50, final_parameters, covariate_row),
        "horizon_75_weeks": weibull_gamma.planning_horizon_weeks(0.75, final_parameters, covariate_row),
        "horizon_90_weeks": weibull_gamma.planning_horizon_weeks(0.90, final_parameters, covariate_row),
        "shortfall_table": example_shortfall,
    })

# 6) Charts (drawn by charts.py)

week_grid = np.arange(0, 157)
curve_contracts = pd.DataFrame({
    "program_group": ["COMPASS", "Discretionary", "Summer Youth Employment", "Neighborhood Development"],
    "log_amount": [median_log_amount] * 4,
    "term_length_years": [1.0] * 4,
    "july_start": [1, 1, 0, 1],  # Summer Youth Employment contracts never start in July
    "registered_at_start": [0] * 4,
    "returning_provider": [1] * 4,
    "has_payment_history": [1] * 4,
    "prior_mean_wait_weeks": [median_prior_wait] * 4,
})
curve_covariates = build_covariates(curve_contracts, chosen_set_name).values
survival_curves_by_program = {}
for curve_index, program_name in enumerate(curve_contracts["program_group"]):
    survival_curves_by_program[program_name] = weibull_gamma.survival(week_grid, final_parameters, curve_covariates[curve_index])

charts.plot_survival_curves(week_grid, survival_curves_by_program, os.path.join(output_folder, "survival_curves_by_program.png"))
charts.plot_calibration_by_program(calibration_by_program, testing_label, os.path.join(output_folder, "test_calibration_by_program.png"))
charts.plot_expected_shortfall(example_summaries, weekly_payroll, os.path.join(output_folder, "expected_shortfall_curve.png"))

# 7) Text report

report_lines = []
report_lines.append(f"Training {training_label}: {len(training_rows)} contracts   Validation FY{validation_fiscal_year}: {len(validation_rows)}   Test {testing_label}: {len(testing_rows)} ({int((testing_rows['paid'] == 0).sum())} still unpaid)")
report_lines.append(f"Final refit {final_label}: {len(final_rows)} contracts ({int((final_rows['paid'] == 0).sum())} right-censored), used for fitted parameters, curves and shortfall tables")
report_lines.append("")
report_lines.append("=== Validation: covariate selection (higher validation log-likelihood is better; lower AIC/BIC is better) ===")
report_lines.append(validation_table.to_string(index=False))
report_lines.append(f"Chosen covariate set: {chosen_set_name}")
report_lines.append("")
report_lines.append(f"=== Fitted parameters (chosen model, refit on {final_label}; converged: {final_fit.mle_retvals['converged']}) ===")
report_lines.append(parameter_table.to_string(index=False))
report_lines.append("Positive beta = paid sooner; negative beta = paid later.")
report_lines.append("")
report_lines.append(f"=== Test ({testing_label}, model trained on {training_label}) ===")
report_lines.append(f"Test log-likelihood: {test_log_likelihood:.1f}")
report_lines.append(f"Model 90% horizon coverage: {test_coverage_low:.1%} to {test_coverage_high:.1%}   (target 90%)   average horizon: {testing_rows['horizon_90_weeks'].mean():.1f} weeks")
report_lines.append("Coverage is a range because some test contracts are still unpaid and have not yet reached their horizon.")
report_lines.append("Actual mean weeks is a lower bound for programs with contracts still unpaid.")
report_lines.append(calibration_by_program.to_string())
report_lines.append("")
for example_summary in example_summaries:
    report_lines.append(f"=== {example_summary['example']}, ${weekly_payroll:,}/week payroll ===")
    report_lines.append(f"Expected wait {example_summary['expected_wait_weeks']} weeks   median {example_summary['median_wait_weeks']} weeks   75% horizon {example_summary['horizon_75_weeks']} weeks   90% horizon {example_summary['horizon_90_weeks']} weeks")
    report_lines.append(example_summary["shortfall_table"].to_string(index=False))
    report_lines.append("")
report_text = "\n".join(report_lines)
print(report_text)
with open(os.path.join(output_folder, "results_report.txt"), "w") as report_file:
    report_file.write(report_text)
