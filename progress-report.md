# Progress report (12/4)

## Overall progress and research questions

Overall, we are on track with our implementation, and currently trying to understand where we can improve it based on what we have seen. Our main questions are how long DYCD contractors wait for their first payment, how that wait differs across contracts, and what those waits imply for the cash reserves a nonprofit might need. We have implemented the Weibull–Gamma model we proposed. Our next focus is checking how well it predicts payments in later years, since payment patterns may change over time.

## What we implemented

- **[prepare_data.py](https://github.com/ananya-ravi-3021/DYCD_Weibull_Gamma/blob/master/prepare_data.py)** preprocesses and joins the DYCD contracts and Checkbook spending CSVs into `model_table.csv`, with one row per registered contract. It cleans dates and contract identifiers, finds the first positive payment, calculates the wait in weeks, and builds the covariates. Contracts with no matched payment are kept and treated as right-censored at the end of the spending data.
- **[weibull_gamma.py](https://github.com/ananya-ravi-3021/DYCD_Weibull_Gamma/blob/master/weibull_gamma.py)** defines our `GenericLikelihoodModel`. It fits the parameters by maximizing log-likelihood, accounting for payments observed within weekly intervals and contracts still unpaid at the observation cutoff. Its three prediction functions calculate payment horizons, expected waiting times, and cash-shortfall scenarios for different reserve amounts. The shortfall calculations assume a fixed weekly payroll and measure the extra cash needed to reach the first payment; they do not model later payments or payment amounts.
- **[run_analysis.py](https://github.com/ananya-ravi-3021/DYCD_Weibull_Gamma/blob/master/run_analysis.py)** runs the analysis. It splits contracts by their starting fiscal year: FY2021–23 for training (5,326 contracts), FY2024 for validation (1,462), and FY2025–26 for testing (733). It fits each candidate on the training data, selects the highest validation log-likelihood, and evaluates that fitted model on the held-out test data. It then separately refits the chosen specification on FY2020–26 for the planning outputs. [charts.py](https://github.com/ananya-ravi-3021/DYCD_Weibull_Gamma/blob/master/charts.py) produces the figures.

## Candidate models and selection

All candidates use the defined Weibull–Gamma model, with the three baseline parameters (`⍺`, `𝛄`, `c`) plus the covariate coefficients. 

Here is the set of potential covariates we came up with, and how we combined them into 6 candidate models (`Model A` - `Model F`):

| Covariate | Type | Coefficients |
|---|---|---:|
| Program type | categorical (5 categories) | 4 |
| July start | bool | 1 |
| Already registered at start | bool | 1 |
| Returning provider | bool | 1 |
| Log contract value | number | 1 |
| Contract length | number | 1 |
| Payment-history indicator | bool | 1 |
| Log prior average wait | number | 1 |
| Discretionary × returning provider | bool | 1 |


| Candidate | Covariates included | Total params | Train AIC | Train BIC | Val LL |
|---|---|---:|---:|---:|---:|
| A | Program type | 7 | 49,248.9 | 49,294.9 | **−6,920.4** |
| B | A + July start + already registered at start | 9 | 47,920.7 | 47,980.0 | −7,978.0 |
| C | B + returning provider | 10 | 47,816.6 | 47,882.4 | −8,115.4 |
| D | C + log contract value + contract length | 12 | 47,561.9 | 47,640.9 | −8,769.8 |
| E | D + payment-history indicator + log prior average wait | 14 | 47,438.8 | 47,530.9 | −8,784.1 |
| F | E + Discretionary × returning-provider interaction | 15 | **47,414.4** | **47,513.1** | −8,865.1 |


### Validation: Candidate Model Evaluation

All six candidates models converge. 

In the validation stage, `Model A` is chosen, because we select the chosen candidate based on validation log likelihood:

```python
chosen_set_name = validation_table.loc[
    validation_table["validation_log_likelihood"].idxmax(),
    "covariate_set"
]
```

Though we also track and report Training AIC/BIC, we select based on validation LL to help avoid choosing a model that's overfit to the training data. For instance, `Model F` wins on AIC/BIC (`F`’s improvement in training fit is big enough to outweigh the complexity penalties having many parameters) but has a worse validation LL (performs worse on unseen data).

As the table shows Model `A` is the one with only 1 covariate, for Program. We knew going into the project that wait times varied by Program Type, which is why its the base covariate for all candidates. And for this set of permutations of additional covariates, adding other covariates hasn't improved performance so far. More combinations could be tested.

### Candidate Model Evaluation

Model A results
![Fitted probability of remaining unpaid by program](outputs/progress_report_survival.png)

*Figure 1. Selected Model A, refitted on FY2020–26. Discretionary contracts have a much higher fitted probability of remaining unpaid for long periods. These are model estimates from the all-years refit, not a test of predictive accuracy.*

## Challenge: overprediction

The main weakness is that predicted waits are often too long. Using the selected model trained on FY2021–23, we get the following results for FY2025–26:

| Program | Test contracts | Reported observed median | Predicted median |
|---|---:|---:|---:|
| COMPASS | 25 | 6 weeks | 15 weeks |
| Discretionary | 47 | 93 weeks* | 106 weeks |
| Neighborhood Development | 69 | 1 week | 5 weeks |
| Other | 508 | 12 weeks* | 24 weeks |
| Summer Youth Employment | 84 | 10 weeks | 8 weeks |

*The observed medians for Discretionary and Other include censored follow-up times, so they are not fully adjusted for censoring. The other three groups have no censored test observations.*

A likely contributor is that some programs had longer waits in the training sample. COMPASS's observed median was 17.5 weeks in training versus 6 in testing; Neighborhood Development's was 5.5 versus 1. Neither group has censored observations in either sample. The model learns those earlier, longer waits and does not currently include a year effect.

This could reflect faster payments for some recent contracts, but we cannot yet attribute it to improved City performance. The Comptroller's April 2025 [*Nonprofit, Nonpayment* report](https://comptroller.nyc.gov/reports/nonprofit-nonpayment/) documents ongoing delays and recommends reforms; it does not establish an improvement in our later sample. Our outcome also covers the entire wait from contract start to first payment, not just contract review time.

The mix of contracts changes too: Discretionary makes up about 68% of training contracts but only 6% of test contracts. Meanwhile, the model's 90% payment horizons cover 96.9%–97.8% of test contracts. This suggests the horizons are generally too conservative on this sample, rather than showing “97% accuracy.”

## Next improvements

- **Account for changes over time.** We can test a fiscal-year trend or train on a more recent window. We would compare these approaches by repeatedly training on earlier years and validating on the next year. A year trend can model gradual change, but cannot guarantee that a future year will follow the same pattern. We should choose changes using validation results rather than tuning directly to the test results already examined.
- **Add censoring-adjusted observed survival curves.** These would show the observed proportion still waiting over time while accounting for incomplete follow-up. Comparing them with the fitted curves would help us see where predictions are too high or low. Confidence intervals would also show how uncertain the comparisons are, especially for smaller program groups.
- **Try a regular Weibull model.** Weibull–Gamma allows contracts to differ in unobserved payment speed. A regular Weibull model would give us a simpler benchmark using the same covariates and censoring treatment. This would help us check whether the extra flexibility actually improves prediction.

## Current barriers

**Understanding changes between years.** We can model time, but first need to understand whether the shorter observed waits reflect faster payments, different contracts, or differences in data coverage. This matters because a trend based on the wrong explanation may not predict future contracts well.

**Distinguishing unpaid contracts from unmatched payments.** Among training contracts, 585 have no matched payment, including 576 Discretionary contracts. We need to check a sample of these records to see whether they represent genuine unpaid contracts, missing matches, or contracts that never proceeded. Correctly recorded censoring is useful information and is not itself a problem.

The Discretionary median prediction of 106 weeks is reasonably close to the reported observed median of 93 weeks, but that only checks the middle of the distribution. Incorrectly treating missing matches as very long waits could still inflate the predicted longest waits, 90% payment horizons, and expected cash shortfalls. A reasonable median therefore does not resolve this concern. We have not established that unmatched payments are causing the overprediction.
