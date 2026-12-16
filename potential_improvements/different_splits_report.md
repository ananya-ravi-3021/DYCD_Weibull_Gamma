# Different chronological splits experiment

Full results: [chronological splits report](../outputs/test-chronological-splits/results_report.txt).

#### tl;dr

The best model changes depending on which year we validate on. 
None specifically reduce the overprediction problem. 

The mix of programs changes changes substantially across years, which could contribute to the flucuation in which model is chosen based on validation year. 

### Motivation:

We had been selecting the model using only FY2024. We wanted to see whether the same models would perform well in other years, and whether including more recent training data would help.

### What we tried

3 splits, training on different number of years each (always starting in 2019). As usual, we fit all 18 candidate models and select the one with highest val LL.

#### Results: a different winner depending on validation year
| Training years | Validation | Winning model | Paid within predicted 50% horizon |
|---|---|---|---:|
| FY2019–22 | FY2023 | F | 48.7% |
| FY2019–23 | FY2024 | K | 57.9% |
| FY2019–24 | FY2025 | E | 77.1% |

### What we learned:

- There isn't one winner across all years, validation year decides which extra covariates (on top of Program) are best. That varies strongly on year for a few reasons:
    - Some program type data is very sparse certain years. For example, these two types have 0 or close to 0 in 2024, so they don't or barley contribute to the model selection:
        | Program | Training FY2019–23 | Validation FY2024 | Test FY2025–26 |
        |:---|---:|---:|---:|
        | Summer Youth | 361 | **0** | 84 |
        | Neighborhood Development | 264 | **5** | 69 |
    - I later found out that DYCD renews Summer Youth contracts in **batches**, on a multi-year cycle, which is why new Summer Youth program contracts flucuate in this pattern (many in one year, 0 in the next).

- So even the most best model doesn't necessarily perform (on test contracts) well on every program type:
    - F's 48.7% coverage in FY2023 looks close to the target. But for Neighborhood Development, its predicted median was 3 weeks vs. an actual 10 weeks
- Year covariates still don't show a benefit-- model Q loses to model I in every validation year.
