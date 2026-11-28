import warnings
import numpy as np
from statsmodels.base.model import GenericLikelihoodModel

# 1. Construction of Weibull-Gamma Model

# Survival function, calculated using 1 - Weibull-Gamma CDF
def survival(week_numbers, parameters, covariates):
    # covariates here are represented on a weekly basis
    c, gamma, alpha = np.exp(parameters[0:3])

    linear_predictor = covariates @ parameters[3:]
    alpha_i = alpha / np.exp(linear_predictor)

    accumulated_time = np.asarray(week_numbers, dtype=float) ** c
    survival_values = (alpha_i / (alpha_i + accumulated_time)) ** gamma

    return survival_values

# Log-likelihood: combines both interval censoring and right censoring
def log_likelihood(parameters, week_numbers, paid_indicator, covariates):

    survival_previous_week = survival(week_numbers - 1, parameters, covariates)
    survival_this_week = survival(week_numbers, parameters, covariates)

    interval_censored_ikelihood = survival_previous_week - survival_this_week
    right_censored_likelihood = survival_this_week
    censored = 1 - np.asarray(paid_indicator)

    likelihood = (1 - censored) * interval_censored_ikelihood + censored * right_censored_likelihood
    log_likelihood_sum = np.sum(np.log(np.clip(likelihood, 1e-300, None)))

    return log_likelihood_sum

# Use GenericLikelihoodModel - create a WeibullGamma model
class WeibullGamma(GenericLikelihoodModel):
    def loglike(self, params):
        X, t = self.exog, self.endog
        censored, covariates = X[:, 0], X[:, 1:]
        return log_likelihood(params, t, 1 - censored, covariates)

def fit(week_numbers, paid_indicator, covariates):
    t = np.asarray(week_numbers, dtype=float)
    censored = 1 - np.asarray(paid_indicator)
    X = np.column_stack([censored, covariates]).astype(float)

    results = WeibullGamma(t, X).fit(start_params=np.random.random(3 + X.shape[1] - 1), method="bfgs", disp=0)
    return results


# 2. Producing Model's Predictions

def planning_horizon_weeks(probability_paid, parameters, covariate_row):
    c, gamma, alpha = np.exp(parameters[0:3])
    linear_predictor = covariate_row @ parameters[3:]
    alpha_i = alpha / np.exp(linear_predictor)

    # how many weeks you need to wait for there to be a x% chance first payment has arrived
    # (this is  1 - S(t), or the CDF rearranged)
    accumulated_time_needed = alpha_i * ((1 - probability_paid) ** (-1 / gamma) - 1)

    # converts t**c back into t, gives a whole number of weeks
    continuous_weeks = accumulated_time_needed ** (1 / c)
    whole_weeks = int(np.ceil(continuous_weeks))
    return whole_weeks

def expected_wait_weeks(parameters, covariate_row, maximum_weeks=3000):
    week_grid = np.arange(0, maximum_weeks + 1)

    # chance that a contract is still unpaid at each of those weeks
    survival_values = survival(week_grid, parameters, covariate_row)

    # adds those chances up -> total is average wait
    expected_weeks = survival_values.sum()
    return expected_weeks

def shortfall_table(parameters, covariate_row, weekly_payroll, reserve_week_options, maximum_weeks=3000):
    table_rows = []
    for reserve_weeks in reserve_week_options:
        weeks_after_reserve = np.arange(reserve_weeks, maximum_weeks + 1)

        # survival computes S(t) for all weeks at once
        survival_after_reserve = survival(weeks_after_reserve, parameters, covariate_row)

        # probability that cash runs out at week R (since the reserve lasts until then)
        probability_cash_runs_out = survival_after_reserve[0]

        # expected cost per week unpaid -> P * S(R) + P * S(R + 1)
        expected_shortfall = weekly_payroll * survival_after_reserve.sum()

        table_rows.append({
            "reserve_weeks": reserve_weeks,
            "reserve_dollars": weekly_payroll * reserve_weeks,
            "probability_cash_runs_out": round(float(probability_cash_runs_out), 3),
            "expected_shortfall_dollars": round(float(expected_shortfall), -2),
        })
    return table_rows
