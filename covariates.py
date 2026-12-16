import numpy as np
import pandas as pd

# year based candidate models (R, Q) use years since 2021
year_reference = 2021

# Covariate builder (all centred so the baseline is a typical COMPASS, median-size, 1-year, new-provider contract)

def build_covariates(contract_rows, covariate_set_name, median_log_amount, median_prior_wait):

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
