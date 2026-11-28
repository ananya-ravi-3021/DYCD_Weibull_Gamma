import sys
import numpy as np
import pandas as pd

contracts_csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/dycd_contracts.csv"
spending_csv_path = sys.argv[2] if len(sys.argv) > 2 else "data/checkbook_spending.csv"
output_csv_path = sys.argv[3] if len(sys.argv) > 3 else "model_table.csv"

# 1) DYCD contracts -> one row per registration

raw_contracts = pd.read_csv(contracts_csv_path, low_memory=False)

# keeps only registered contracts
registered_contracts = raw_contracts[raw_contracts["Contract Status"] == "Registered"].copy()

# cleans up this column, turns text into a number
registered_contracts["total_amount_funded"] = (
    registered_contracts["Total Amount Funded"].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
)

# repairs registration numbers: the DYCD file has lost trailing zeros (e.g. 20228802850 is stored as 2022880285),
# so numbers shorter than 11 digits are padded back with zeros on the right; otherwise they never match Checkbook
registered_contracts["Registration Number"] = (
    registered_contracts["Registration Number"].astype(str).str.ljust(11, "0").astype("int64")
)

# turned from text into real dates
registered_contracts["term_start_date"] = pd.to_datetime(registered_contracts["Term Start Date"])
registered_contracts["term_end_date"] = pd.to_datetime(registered_contracts["Term End Date"])
registered_contracts["registration_date"] = pd.to_datetime(registered_contracts["Registration Date"])

# Registration number = contract id (used to match payments with Checkbook)
registrations = registered_contracts.groupby("Registration Number").agg(
    # nonprofit holding contract
    provider=("Provider", "first"),

    # program type
    major_program=("Major Program", "first"),

    # when the contract starts and ends
    term_start_date=("term_start_date", "first"),
    term_end_date=("term_end_date", "first"),

    # when the contract was registered
    registration_date=("registration_date", "min"),

    # contract value in dollars (the largest, if several)
    total_amount_funded=("total_amount_funded", "max"),
).reset_index()
registrations = registrations.rename(columns={"Registration Number": "registration_number"})

# 2) Checkbook NYC -> first positive payment per contract

raw_spending = pd.read_csv(spending_csv_path, low_memory=False, usecols=["Contract ID", "Check Amount", "Issue Date"])

# Creates a new column for registration number
# Strips the CT1260 (where 260 is DYCD's agency code from each Contract ID)
# Recovers the registration number matching in the DYCD data
registration_number_text = raw_spending["Contract ID"].astype(str).str.extract(r"^CT1260(\d{11})$")[0]

# converts to string
raw_spending["registration_number"] = pd.to_numeric(registration_number_text, errors="coerce")

# Turns payment date from text into real date
raw_spending["issue_date"] = pd.to_datetime(raw_spending["Issue Date"])

# marks and preserves the payments worth keeping (valid reg number and positive amount)
is_matched_positive_payment = raw_spending["registration_number"].notna() & (raw_spending["Check Amount"] > 0)
matched_payments = raw_spending[is_matched_positive_payment]

# groups the payments by contract and takes the earliest date in each group
# we are only looking at first payments so later ones can be ignored
first_payment_dates = matched_payments.groupby("registration_number")["issue_date"].min().rename("first_payment_date")

# finds latest payment data in the Checkbook file (where payment data stops)
spending_data_end_date = raw_spending["issue_date"].max()

# merges the firs payment of each contract to the contracts table
registrations = registrations.merge(first_payment_dates, left_on="registration_number", right_index=True, how="left")

# 3) Outcome: weeks from contract start to first payment
# every contract is kept: one with no payment found counts as still waiting (right-censored) at the data end date

# 1 if a first payment date was found, 0 if not
registrations["paid"] = registrations["first_payment_date"].notna().astype(int)

# date the wait ends for each contract
end_of_wait_date = registrations["first_payment_date"].fillna(spending_data_end_date)

# wait days -> days - contract start date
registrations["wait_days"] = (end_of_wait_date - registrations["term_start_date"]).dt.days.clip(lower=0)

# week for paid contracts
paid_week_number = np.ceil(registrations["wait_days"].clip(lower=1) / 7)

# week for unpaid contracts, divided by 7 from days and rounded down
censored_week_number = np.floor(registrations["wait_days"] / 7)

# picks the right value for each contract (up for paid,  rounded down for censored)
registrations["week_number"] = np.where(registrations["paid"] == 1, paid_week_number, censored_week_number).astype(int)

# 4) Covariates known on the start date

program_groups = {
    "Tax Levy/Discretionary Group": "Discretionary",
    "COMPASS Programs": "COMPASS",
    "Summer Youth Employment": "Summer Youth Employment",
    "Neighborhood Development Group": "Neighborhood Development",
}
registrations["program_group"] = registrations["major_program"].map(program_groups).fillna("Other")
registrations["term_length_years"] = (registrations["term_end_date"] - registrations["term_start_date"]).dt.days / 365.25
registrations["log_amount"] = np.log(registrations["total_amount_funded"].clip(lower=1000))

# July start: the contract starts in July, the first month of the City's fiscal year
registrations["july_start"] = (registrations["term_start_date"].dt.month == 7).astype(int)

# registered at start: the contract was already registered on or before its start date
registrations["registered_at_start"] = (registrations["registration_date"] <= registrations["term_start_date"]).astype(int)

# checks if the nonprofit had an earlier contract in the data, or 0 if this is the first
first_start_by_provider = registrations.groupby("provider")["term_start_date"].transform("min")

# i.e a provider with contracts starting in July 2021, July 2022 and July 2023 gets 0, 1, 1.
registrations["returning_provider"] = (registrations["term_start_date"] > first_start_by_provider).astype(int)

# payment history covariate, average wait in weeks on provider's earlier contracts
prior_wait_weeks_list = []

for row_index, contract_row in registrations.iterrows():
    same_provider = registrations["provider"] == contract_row["provider"]
    paid_before_start = registrations["first_payment_date"] < contract_row["term_start_date"]
    earlier_paid_contracts = registrations[same_provider & paid_before_start]
    if len(earlier_paid_contracts) == 0:
        prior_wait_weeks_list.append(np.nan)
    else:
        prior_wait_weeks_list.append(earlier_paid_contracts["wait_days"].mean() / 7)
registrations["prior_mean_wait_weeks"] = prior_wait_weeks_list
registrations["has_payment_history"] = registrations["prior_mean_wait_weeks"].notna().astype(int)

# every contract gets its start date in fiscal year terms (NYC fiscal year ending is June 30)
start_year = registrations["term_start_date"].dt.year
starts_in_second_half = registrations["term_start_date"].dt.month >= 7
registrations["start_fiscal_year"] = np.where(starts_in_second_half, start_year + 1, start_year)

# 5) Summary of information
# Covariates used by the model:
#   program_group          - program type (COMPASS, Discretionary, Summer Youth Employment, Neighborhood Development, Other)
#   log_amount             - log of the contract value in dollars
#   term_length_years      - contract length in years
#   july_start             - 1 if the contract starts in July
#   registered_at_start    - 1 if the contract was registered on or before its start date
#   returning_provider     - 1 if the provider had an earlier contract in the data
#   has_payment_history    - 1 if the provider had an earlier contract already paid before this start date
#   prior_mean_wait_weeks  - average wait (weeks) on those earlier paid contracts; missing if none

# 
output_columns = [
    # covariates
    "program_group", "log_amount", "term_length_years", "july_start", "registered_at_start",
    "returning_provider", "has_payment_history", "prior_mean_wait_weeks",
    # outcome
    "week_number", "paid",
    # train / validation / test label
    "start_fiscal_year",
    # reference only
    "registration_number", "provider", "major_program",
    "term_start_date", "term_end_date", "registration_date", "first_payment_date",
    "total_amount_funded", "wait_days",
]
model_table = registrations[output_columns].sort_values("term_start_date")
model_table.to_csv(output_csv_path, index=False)

print(f"Spending data ends: {spending_data_end_date.date()}")
print(f"Rows written: {len(model_table)}   paid: {model_table['paid'].sum()}   censored: {(model_table['paid'] == 0).sum()}")
print(model_table.groupby("start_fiscal_year")["paid"].agg(["size", "mean"]).round(2).to_string())
