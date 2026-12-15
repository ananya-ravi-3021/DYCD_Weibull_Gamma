import sys
import os
import json
import numpy as np
import pandas as pd
import weibull_gamma
import weibull
import charts

# data file to load
model_table_path = sys.argv[1] if len(sys.argv) > 1 else "model_table.csv"

# where results are saved
output_folder = sys.argv[2] if len(sys.argv) > 2 else "outputs"
os.makedirs(output_folder, exist_ok=True)

# which model to fit: "weibull_gamma" (default) or "weibull" (regular Weibull, no gamma mixing)
model_family = sys.argv[3] if len(sys.argv) > 3 else "weibull_gamma"
# both files have the same functions, so the rest of the script calls survival_model.fit, survival_model.survival, etc.
survival_model = {"weibull_gamma": weibull_gamma, "weibull": weibull}[model_family]

# which fiscal years are used for training / validation / testing
# some test contracts are still unpaid (right-censored)
#   "from-2019": default, the longest training window
#   "from-2021": the split used in the progress report
#   "through-2024": everything moved one year later, so training includes FY2024
year_splits = {
    "from-2019":    {"training": [2019, 2020, 2021, 2022, 2023], "validation": 2024, "testing": [2025, 2026]},
    "from-2021":    {"training": [2021, 2022, 2023],             "validation": 2024, "testing": [2025, 2026]},
    "through-2024": {"training": [2021, 2022, 2023, 2024],       "validation": 2025, "testing": [2026]},
}
split_name = sys.argv[4] if len(sys.argv) > 4 else "from-2019"
training_fiscal_years = year_splits[split_name]["training"]
validation_fiscal_year = year_splits[split_name]["validation"]
testing_fiscal_years = year_splits[split_name]["testing"]

# refit the chosen model on all of FY2020-FY2026 for planning outputs
final_fiscal_years = list(range(2020, 2027))
year_reference = 2021
planning_fiscal_year = 2026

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

# FY 2019-2023
training_label = f"FY{training_fiscal_years[0]}-FY{training_fiscal_years[-1]}"

# FY 2025-2026 (just FY2026 if testing on one year)
testing_label = f"FY{testing_fiscal_years[0]}-FY{testing_fiscal_years[-1]}" if len(testing_fiscal_years) > 1 else f"FY{testing_fiscal_years[0]}"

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
    years_since_2021 = contract_rows["start_fiscal_year"].astype(float) - year_reference

    all_columns = {
        "Discretionary": program_discretionary,
        "Summer Youth Employment": program_summer_youth,
        "Neighborhood Development": program_neighborhood,
        "Other program": program_other,
        "July start": july_start,
        "registered at start": registered_at_start,
        "returning provider": returning_provider,
        # year covariate: an integer of years since 2021
        "start year": years_since_2021,
        # interactions with year
        "Discretionary x year": program_discretionary * years_since_2021,
        "Summer Youth Employment x year": program_summer_youth * years_since_2021,
        "Neighborhood Development x year": program_neighborhood * years_since_2021,
        "Other program x year": program_other * years_since_2021,
        "log contract value": log_amount_centred,
        "term length (years - 1)": term_length_centred,
        "has payment history": has_history,
        "log prior wait (history)": log_prior_wait_centred,
        "Discretionary x returning": program_discretionary * returning_provider,
        "Neighborhood Development x returning": program_neighborhood * returning_provider,
        "Other program x returning": program_other * returning_provider,
        "Discretionary x has payment history": program_discretionary * has_history,
        "Neighborhood Development x has payment history": program_neighborhood * has_history,
        "Other program x has payment history": program_other * has_history,
    }

    # tests six specific combinations that build on each other
    program_columns = ["Discretionary", "Summer Youth Employment", "Neighborhood Development", "Other program"]
    set_b_columns = program_columns + ["July start", "registered at start"]
    set_c_columns = set_b_columns + ["returning provider"]
    set_d_columns = set_c_columns + ["log contract value", "term length (years - 1)"]
    set_e_columns = set_d_columns + ["has payment history", "log prior wait (history)"]
    set_f_columns = set_e_columns + ["Discretionary x returning"]

    # six more combinations that each add only one idea to program (not built on each other),
    # so one covariate that does not carry over to the validation year cannot sink the others
    set_g_columns = program_columns + ["July start"]
    set_h_columns = program_columns + ["registered at start"]
    set_i_columns = program_columns + ["returning provider"]
    set_j_columns = program_columns + ["log contract value", "term length (years - 1)"]
    set_k_columns = program_columns + ["has payment history", "log prior wait (history)"]
    set_l_columns = program_columns + ["returning provider", "Discretionary x returning"]

    # interactions for the other programs: does being a returning provider (or having payment history) matter more in some programs?
    # there is no Summer Youth Employment interaction because only 2 training contracts there are from new providers,
    # and COMPASS is the baseline program, so its effect is the plain "returning provider" coefficient
    set_m_columns = program_columns + ["returning provider", "Other program x returning"]
    set_n_columns = program_columns + ["returning provider", "Neighborhood Development x returning"]
    set_o_columns = program_columns + ["returning provider", "Discretionary x returning", "Neighborhood Development x returning", "Other program x returning"]
    set_p_columns = program_columns + ["has payment history", "log prior wait (history)", "Discretionary x has payment history",
                                       "Neighborhood Development x has payment history", "Other program x has payment history"]
    # on top of current best (model i), try adding plain year, then year/program interactions
    set_q_columns = set_i_columns + ["start year"]
    set_r_columns = set_q_columns + [f"{program} x year" for program in program_columns]

    covariate_sets = {
        "A: program": program_columns,
        "B: + July start, registered at start": set_b_columns,
        "C: + returning provider": set_c_columns,
        "D: + value, length": set_d_columns,
        "E: + payment history": set_e_columns,
        "F: + interaction": set_f_columns,
        "G: program + July start": set_g_columns,
        "H: program + registered at start": set_h_columns,
        "I: program + returning provider": set_i_columns,
        "J: program + value, length": set_j_columns,
        "K: program + payment history": set_k_columns,
        "L: program + returning provider, interaction": set_l_columns,
        "M: program + returning provider, Other x returning": set_m_columns,
        "N: program + returning provider, Neighborhood x returning": set_n_columns,
        "O: program + returning provider, all program x returning": set_o_columns,
        "P: program + payment history, all program x history": set_p_columns,
        "Q: program + returning provider + year": set_q_columns,
        "R: program + returning provider + year, program x year": set_r_columns,
    }

    chosen_column_names = covariate_sets[covariate_set_name]
    covariate_table = pd.DataFrame({name: all_columns[name] for name in chosen_column_names})
    return covariate_table

covariate_set_names = [
    "A: program", "B: + July start, registered at start", "C: + returning provider", "D: + value, length", "E: + payment history", "F: + interaction",
    "G: program + July start", "H: program + registered at start", "I: program + returning provider",
    "J: program + value, length", "K: program + payment history", "L: program + returning provider, interaction",
    "M: program + returning provider, Other x returning", "N: program + returning provider, Neighborhood x returning",
    "O: program + returning provider, all program x returning", "P: program + payment history, all program x history",
    "Q: program + returning provider + year",
    "R: program + returning provider + year, program x year",
]

# 3) Validation: fit each covariate set on the training years, score log-likelihood on the validation year

validation_results = []
fitted_models = {}
for covariate_set_name in covariate_set_names:

    # build covariates from the training data
    training_covariates = build_covariates(training_rows, covariate_set_name).values

    # calculates the log-likelihood for the training covariates
    model_fit = survival_model.fit(training_rows["week_number"].values, training_rows["paid"].values, training_covariates)
    
    # build covariates from the validation data
    validation_covariates = build_covariates(validation_rows, covariate_set_name).values

    # calculates the log-likelihood for the validation covariates
    # one closest to 0 wins
    validation_log_likelihood = survival_model.log_likelihood(
        model_fit.params, validation_rows["week_number"].values, validation_rows["paid"].values, validation_covariates
    )
    fitted_models[covariate_set_name] = model_fit

    # test log-likelihood for every set: a second out-of-sample check, reported only (never used to pick the model)
    set_testing_covariates = build_covariates(testing_rows, covariate_set_name).values
    set_test_log_likelihood = survival_model.log_likelihood(
        model_fit.params, testing_rows["week_number"].values, testing_rows["paid"].values, set_testing_covariates
    )

    # AIC and BIC worked out by hand from the training log-likelihood
    # (statsmodels miscounts the parameters of a GenericLikelihoodModel, so its .aic and .bic are slightly off)
    #   AIC = 2 * parameters - 2 * log-likelihood
    #   BIC = parameters * log(contracts) - 2 * log-likelihood
    parameter_count = len(model_fit.params)
    train_aic = 2 * parameter_count - 2 * model_fit.llf
    train_bic = parameter_count * np.log(len(training_rows)) - 2 * model_fit.llf

    validation_results.append({
        "covariate_set": covariate_set_name,
        "parameters": parameter_count,
        "train_log_likelihood": round(model_fit.llf, 1),
        "train_AIC": round(train_aic, 1),
        "train_BIC": round(train_bic, 1),
        "validation_log_likelihood": round(validation_log_likelihood, 1),
        "test_log_likelihood": round(set_test_log_likelihood, 1),
        "converged": model_fit.mle_retvals["converged"],
    })
validation_table = pd.DataFrame(validation_results)

# rank of each set under each criterion (1 = best): lowest AIC, lowest BIC, highest validation log-likelihood
validation_table["AIC_rank"] = validation_table["train_AIC"].rank(method="min").astype(int)
validation_table["BIC_rank"] = validation_table["train_BIC"].rank(method="min").astype(int)
validation_table["validation_rank"] = validation_table["validation_log_likelihood"].rank(method="min", ascending=False).astype(int)
validation_table.to_csv(os.path.join(output_folder, "validation_covariate_selection.csv"), index=False)

best_by_aic = validation_table.loc[validation_table["train_AIC"].idxmin(), "covariate_set"]
best_by_bic = validation_table.loc[validation_table["train_BIC"].idxmin(), "covariate_set"]

# the model is still chosen by validation log-likelihood; AIC and BIC are reported alongside for comparison
chosen_set_name = validation_table.loc[validation_table["validation_log_likelihood"].idxmax(), "covariate_set"]
chosen_fit = fitted_models[chosen_set_name]
chosen_parameters = chosen_fit.params
chosen_covariate_names = list(build_covariates(training_rows, chosen_set_name).columns)

# 4) Test on the held-out recent years: expected wait, median, 90% horizon, coverage

testing_covariates = build_covariates(testing_rows, chosen_set_name).values

testing_rows["expected_wait_weeks"] = [survival_model.expected_wait_weeks(chosen_parameters, row) for row in testing_covariates]

# how many weeks you need to wait for there to be a 50% chance first payment has arrived 
testing_rows["median_wait_weeks"] = [survival_model.planning_horizon_weeks(0.50, chosen_parameters, row) for row in testing_covariates]

# how many weeks you need to wait for there to be a 75% chance first payment has arrived 
testing_rows["horizon_75_weeks"] = [survival_model.planning_horizon_weeks(0.75, chosen_parameters, row) for row in testing_covariates]

# how many weeks you need to wait for there to be a 90% chance first payment has arrived 
testing_rows["horizon_90_weeks"] = [survival_model.planning_horizon_weeks(0.90, chosen_parameters, row) for row in testing_covariates]

# HOW WELL IT DID AGAINST THE HORIZONS - tests whether the model's horizon is really a valid horizon
#
# Example with four real test contracts:
#
#   contract            paid?  weeks waited  90% horizon   within_horizon  outcome_unknown  within_or_unknown
#   A  Discretionary    yes    87            330           True            False            True      -> hit
#   B  Other            yes    84            73            False           False            False     -> miss (paid after its horizon)
#   C  Discretionary    no     124 so far    330           False           True             True      -> unknown (could still be paid in time)
#   D  Other            no     124 so far    73            False           False            False     -> miss (horizon already passed)
#
# Over all 733 test contracts: 710 hits, 9 paid late, 7 unknown, 7 unpaid past their horizon.
#   test_coverage_low  = 710 / 733       = 96.9%   (unknowns counted as misses)
#   test_coverage_high = (710 + 7) / 733 = 97.8%   (unknowns counted as hits)
#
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

# the same hit / unknown check repeated for the 50%, 75% and 90% horizons, overall and for each program
# a well-calibrated model has about 50% of contracts paid within the 50% horizon, 75% within the 75% horizon, and so on
horizon_columns = {50: "median_wait_weeks", 75: "horizon_75_weeks", 90: "horizon_90_weeks"}
coverage_rows = []
program_groups_to_report = [("All programs", testing_rows)] + list(testing_rows.groupby("program_group"))
for program_name, program_rows in program_groups_to_report:
    coverage_row = {"program_group": program_name, "contracts": len(program_rows), "still_unpaid": int((program_rows["paid"] == 0).sum())}
    for target_percent, horizon_column in horizon_columns.items():
        paid_within = (program_rows["paid"] == 1) & (program_rows["week_number"] <= program_rows[horizon_column])
        outcome_unknown = (program_rows["paid"] == 0) & (program_rows["week_number"] < program_rows[horizon_column])
        coverage_row[f"coverage_{target_percent}_low"] = round(paid_within.mean(), 3)
        coverage_row[f"coverage_{target_percent}_high"] = round((paid_within | outcome_unknown).mean(), 3)
    coverage_rows.append(coverage_row)
coverage_by_horizon = pd.DataFrame(coverage_rows)
coverage_by_horizon.to_csv(os.path.join(output_folder, "test_coverage_by_horizon.csv"), index=False)

# TEST LOG_LIKELIHOOD

test_log_likelihood = survival_model.log_likelihood(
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
final_fit = survival_model.fit(final_rows["week_number"].values, final_rows["paid"].values, final_covariates)
final_parameters = final_fit.params

# baseline params are fitted on the log scale, so exp turns them back
# (c, gamma, alpha for Weibull-Gamma; c, alpha for Weibull)
number_of_baseline_parameters = survival_model.number_of_baseline_parameters
parameter_rows = []
# baseline params first
for baseline_name, baseline_value in zip(survival_model.baseline_parameter_names, np.exp(final_parameters[:number_of_baseline_parameters])):
    parameter_rows.append({"parameter": baseline_name, "estimate": baseline_value})
# then one beta per covariate
for covariate_name, coefficient_value in zip(chosen_covariate_names, final_parameters[number_of_baseline_parameters:]):
    parameter_rows.append({"parameter": f"beta: {covariate_name}", "estimate": coefficient_value})
parameter_table = pd.DataFrame(parameter_rows)
parameter_table["estimate"] = parameter_table["estimate"].round(4)
parameter_table.to_csv(os.path.join(output_folder, "fitted_parameters.csv"), index=False)

# 5) Shortfall tables for example contracts (from the all-years refit)

# two hypothetical/fake contracts used to demonstrate planning outputs
example_contracts = pd.DataFrame({
    "example_name": [f"COMPASS, returning, 2-year, FY{planning_fiscal_year}",
                     f"Discretionary, returning, 1-year, FY{planning_fiscal_year}"],
    "start_fiscal_year": [planning_fiscal_year] * 2,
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
    example_shortfall = pd.DataFrame(survival_model.shortfall_table(final_parameters, covariate_row, weekly_payroll, reserve_week_options))
    file_stub = example_name.split(",")[0].lower()
    example_shortfall.to_csv(os.path.join(output_folder, f"shortfall_table_{file_stub}.csv"), index=False)
    example_summaries.append({
        "example": example_name,
        "expected_wait_weeks": round(survival_model.expected_wait_weeks(final_parameters, covariate_row), 1),
        "median_wait_weeks": survival_model.planning_horizon_weeks(0.50, final_parameters, covariate_row),
        "horizon_75_weeks": survival_model.planning_horizon_weeks(0.75, final_parameters, covariate_row),
        "horizon_90_weeks": survival_model.planning_horizon_weeks(0.90, final_parameters, covariate_row),
        "shortfall_table": example_shortfall,
    })

# 6) Charts (drawn by charts.py)

week_grid = np.arange(0, 157)
curve_contracts = pd.DataFrame({
    "start_fiscal_year": [planning_fiscal_year] * 4,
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
    survival_curves_by_program[program_name] = survival_model.survival(week_grid, final_parameters, curve_covariates[curve_index])

charts.plot_survival_curves(week_grid, survival_curves_by_program, os.path.join(output_folder, "survival_curves_by_program.png"), planning_fiscal_year)
charts.plot_calibration_by_program(calibration_by_program, testing_label, os.path.join(output_folder, "test_calibration_by_program.png"))
charts.plot_expected_shortfall(example_summaries, weekly_payroll, os.path.join(output_folder, "expected_shortfall_curve.png"))
charts.plot_coverage_by_horizon(coverage_by_horizon, testing_label, os.path.join(output_folder, "test_coverage_by_horizon.png"))
charts.plot_model_comparison(validation_table, chosen_set_name, os.path.join(output_folder, "model_comparison.png"))

# 7) Text report

report_lines = []
report_lines.append(f"Model: {model_family}   Year split: {split_name}")
report_lines.append(f"Training {training_label}: {len(training_rows)} contracts   Validation FY{validation_fiscal_year}: {len(validation_rows)}   Test {testing_label}: {len(testing_rows)} ({int((testing_rows['paid'] == 0).sum())} still unpaid)")
report_lines.append(f"Final refit {final_label}: {len(final_rows)} contracts ({int((final_rows['paid'] == 0).sum())} right-censored), used for fitted parameters, curves and shortfall tables")
report_lines.append("")
report_lines.append("=== Validation: covariate selection (higher validation log-likelihood is better; lower AIC/BIC is better) ===")
report_lines.append(validation_table.to_string(index=False))
report_lines.append(f"Best by training AIC: {best_by_aic}")
report_lines.append(f"Best by training BIC: {best_by_bic}")
report_lines.append(f"Best by validation log-likelihood: {chosen_set_name}")
report_lines.append(f"Chosen covariate set (by validation log-likelihood): {chosen_set_name}")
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
report_lines.append("Coverage of the 50%, 75% and 90% horizons (share of test contracts paid within each; low counts unknowns as misses, high as hits):")
report_lines.append(coverage_by_horizon.to_string(index=False))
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
