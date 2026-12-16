import pandas as pd

def evaluate_model(survival_model, chosen_parameters, testing_rows, testing_covariates):
    testing_rows = testing_rows.copy()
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
    # Example calculation for 733 contracts with 710 hits, 9 paid late, 7 unknown, 7 unpaid past their horizon.
    #   test_coverage_low  = 710 / 733       = 96.9%   (unknowns counted as misses)
    #   test_coverage_high = (710 + 7) / 733 = 97.8%   (unknowns counted as hits)
    #
    # true when the contract was paid, and in a week no later than 90% horizon
    testing_rows["paid_within_horizon"] = (testing_rows["paid"] == 1) & (testing_rows["week_number"] <= testing_rows["horizon_90_weeks"])

    # horizon outcome unknown -> contract is still unpaid, but the data ends before its 90%
    testing_rows["horizon_outcome_unknown"] = (testing_rows["paid"] == 0) & (testing_rows["week_number"] < testing_rows["horizon_90_weeks"])

    # either of the above 2 are true
    testing_rows["paid_within_horizon_or_unknown"] = testing_rows["paid_within_horizon"] | testing_rows["horizon_outcome_unknown"]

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

    return testing_rows, coverage_by_horizon, calibration_by_program
