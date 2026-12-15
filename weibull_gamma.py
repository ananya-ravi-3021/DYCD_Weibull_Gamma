import warnings
import numpy as np
from statsmodels.base.model import GenericLikelihoodModel

# names of the baseline parameters (the ones before the covariate coefficients)
baseline_parameter_names = ["c (Weibull shape)", "gamma (gamma shape)", "alpha (gamma scale)"]
number_of_baseline_parameters = len(baseline_parameter_names)

# 1. Construction of Weibull-Gamma Model

# Survival: 1 - WG CDF
# probability contract i is unpaid after t weeks
def survival(week_t, params, X):
    c, gamma, alpha = np.exp(params[0:3])
    beta = params[3:]

    # with covariates X, a_i = a/exp(X @ Beta)
    alpha_i = alpha / np.exp(X @ beta)

    # S_i(t) = (alpha_i / (alpha_i + t**c))**gamma
    accumulated_time = np.asarray(week_t, dtype=float) ** c
    survival_values = (alpha_i / (alpha_i + accumulated_time)) ** gamma

    return survival_values

# LL: combines both interval censoring and right censoring
def log_likelihood(params, week_t, paid_indicator, X):

    survival_prev_week = survival(week_t - 1, params, X)
    survival_this_week = survival(week_t, params, X)

    # S(t-1) - S(t)
    interval_censored_ikelihood = survival_prev_week - survival_this_week
    # S(t)
    right_censored_likelihood = survival_this_week
    
    r_censored = 1 - np.asarray(paid_indicator)
    likelihood = (1 - r_censored) * interval_censored_ikelihood + r_censored * right_censored_likelihood

    # clip min to avoid log(0)
    LL_sum = np.sum(np.log(np.clip(likelihood, 1e-300, None)))

    return LL_sum

# Use GenericLikelihoodModel to create a WeibullGamma model
class WeibullGamma(GenericLikelihoodModel):
    def __init__(self, endog, exog, **kwargs):

        # Statsmodels was miscounting the custom model’s params
        super().__init__(endog, exog, **kwargs)
        # The censoring column is data; fitted parameters are c, gamma, alpha and beta.
        self.data.xnames = ["log_c", "log_gamma", "log_alpha"] + [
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

    # c, gamma, alpha, plus params in X
    num_params = 3 + (X.shape[1] - 1)

    results = WeibullGamma(t, X).fit(start_params=np.random.random(num_params), method="bfgs", disp=0)
    return results


# 2. Producing Model's Predictions

def planning_horizon_weeks(probability_paid, params, covariate_row):
    c, gamma, alpha = np.exp(params[0:3])
    beta = params[3:]
    
    alpha_i = alpha / np.exp(covariate_row @ beta)

    # how many weeks you need to wait for there to be a x% chance first payment has arrived
    # (this is  1 - S(t), or the CDF rearranged)
    accumulated_time_needed = alpha_i * ((1 - probability_paid) ** (-1 / gamma) - 1)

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
