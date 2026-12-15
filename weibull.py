import numpy as np
from statsmodels.base.model import GenericLikelihoodModel

# Regular Weibull: same as weibull_gamma.py but without the gamma mixing (no gamma param)
# has the same functions as weibull_gamma.py so run_analysis.py can swap between the two

# names of the baseline params (the ones before the betas)
baseline_parameter_names = ["c (Weibull shape)", "alpha (Weibull scale)"]
number_of_baseline_parameters = len(baseline_parameter_names)

# 1. Construction of Weibull Model

# Cumulative hazard: H_i(t) = t**c / alpha_i
# (the part inside the exponent of the Weibull survival)
def cumulative_hazard(week_t, params, X):
    c, alpha = np.exp(params[0:2])
    beta = params[2:]

    # with covariates X, a_i = a/exp(X @ Beta)
    alpha_i = alpha / np.exp(X @ beta)

    # H_i(t) = t**c / alpha_i
    accumulated_time = np.asarray(week_t, dtype=float) ** c
    hazard_values = accumulated_time / alpha_i

    return hazard_values

# Survival: 1 - Weibull CDF
# probability contract i is unpaid after t weeks
def survival(week_t, params, X):

    # S_i(t) = exp(-H_i(t)) = exp(-t**c / alpha_i)
    survival_values = np.exp(-cumulative_hazard(week_t, params, X))

    return survival_values

# LL: combines both interval censoring and right censoring
def log_likelihood(params, week_t, paid_indicator, X):

    hazard_prev_week = cumulative_hazard(week_t - 1, params, X)
    hazard_this_week = cumulative_hazard(week_t, params, X)

    # works in logs the whole way (unlike WG): S(t) rounds to exactly 0 for long waits here, and log(0) breaks the fit

    # log(S(t-1) - S(t)) = -H(t-1) + log(1 - exp(-(H(t) - H(t-1))))
    hazard_added_this_week = np.clip(hazard_this_week - hazard_prev_week, 1e-300, None)
    interval_censored_log_likelihood = -hazard_prev_week + np.log(-np.expm1(-hazard_added_this_week))
    # log(S(t)) = -H(t)
    right_censored_log_likelihood = -hazard_this_week

    r_censored = 1 - np.asarray(paid_indicator)
    log_likelihood_values = (1 - r_censored) * interval_censored_log_likelihood + r_censored * right_censored_log_likelihood

    # clip min to avoid -infinity
    LL_sum = np.sum(np.clip(log_likelihood_values, np.log(1e-300), None))

    return LL_sum

# Use GenericLikelihoodModel to create a Weibull model
class Weibull(GenericLikelihoodModel):
    def __init__(self, endog, exog, **kwargs):

        # Statsmodels was miscounting the custom model's params
        super().__init__(endog, exog, **kwargs)
        # The censoring column is data; fitted parameters are c, alpha and beta.
        self.data.xnames = ["log_c", "log_alpha"] + [
            f"beta_{i}" for i in range(self.exog.shape[1] - 1)
        ]
        self.nparams = len(self.data.xnames)
        self.df_model = self.nparams - self.k_constant
        self.df_resid = len(self.endog) - self.nparams

    def loglike(self, params):
        X, t = self.exog, self.endog
        r_censored, covariates = X[:, 0], X[:, 1:]
        return log_likelihood(params, t, 1 - r_censored, covariates)

def fit(week_t, paid_indicator, covars):
    t = np.asarray(week_t, dtype=float)
    r_censored = 1 - np.asarray(paid_indicator)

    # first elt is flag for right-censoring, rest are covariates
    X = np.column_stack([r_censored, covars]).astype(float)

    # c, alpha, plus params in X
    num_params = 2 + (X.shape[1] - 1)

    # starts at c = 1, alpha = average wait, betas = 0
    # (WG uses a random start, but a random start here can be too far off for the fit to move)
    start_params = np.zeros(num_params)
    start_params[1] = np.log(t.mean())

    results = Weibull(t, X).fit(start_params=start_params, method="bfgs", maxiter=500, disp=0)
    return results


# 2. Producing Model's Predictions

def planning_horizon_weeks(probability_paid, params, covariate_row):
    c, alpha = np.exp(params[0:2])
    beta = params[2:]

    alpha_i = alpha / np.exp(covariate_row @ beta)

    # how many weeks you need to wait for there to be a x% chance first payment has arrived
    # (this is  1 - S(t), or the CDF rearranged)
    accumulated_time_needed = -alpha_i * np.log(1 - probability_paid)

    # converts t**c back into t, gives a whole number of weeks
    continuous_weeks = accumulated_time_needed ** (1 / c)
    whole_weeks = int(np.ceil(continuous_weeks))
    return whole_weeks

def expected_wait_weeks(params, covariate_row, maximum_weeks=3000):
    week_grid = np.arange(0, maximum_weeks + 1)

    # chance that a contract is still unpaid at each of those weeks
    survival_values = survival(week_grid, params, covariate_row)

    # adds those chances up -> total is average wait
    expected_weeks = survival_values.sum()
    return expected_weeks

def shortfall_table(params, covariate_row, weekly_payroll, reserve_week_options, maximum_weeks=3000):
    table_rows = []
    for reserve_weeks in reserve_week_options:
        weeks_after_reserve = np.arange(reserve_weeks, maximum_weeks + 1)

        # survival computes S(t) for all weeks at once
        survival_after_reserve = survival(weeks_after_reserve, params, covariate_row)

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
