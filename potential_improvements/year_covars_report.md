# Year covariate experiment

#### tl;dr
the model cannot learn and reflect the general decrease in wait times of later years (post ~2023 across the board) because the training data years are not necessarily declining (only Discretionary).

### Motivation:
- Model I overpredicted payment waits for several programs in the later years. This led us to think payment times generally decreased over time, and that adding start year could help the model learn that improvement.
- So we adding two new types: a start year covariate (Model Q) and a program x start year interaction (Model R)
- Neither improved validation or test LL

### It didn't work:

Overprediction in the later years can't be learned by the model... there isn't necessarily a steady downward trend in the training data that can be learned. We see that by looking more closely at the below tables.

The patterns in the training data are not the same as those of the later years...
- it's only Discretionary that steadily decreases, so that's the only program type this trend could be successfully learned from
- the others go up before coming down... but the model extends the pattern learned during training, so it can't capture the later drop
- the sparsity of contracts for certain program years leads to extreme interpolation for the interaction model

### Takeaway:
The problem seems to be the training window. A pattern learned from FY2021–23 won't necessarily describe later years. Making the pattern more flexible won't necessarily help. But we don't want to mix all the data...

## Median wait

| Program | FY2021 | FY2022 | FY2023 | FY2024 | FY2025 | FY2026 |
|---|---:|---:|---:|---:|---:|---:|
| COMPASS | 7 | 19 | 40 | 3† | 6 | 1 |
| Discretionary | 100† | 95† | 96† | 94† | 93† | 63 |
| Neighborhood Development | 3 | — | 10 | 77† | — | 1 |
| Other | 17.5† | 43† | 39† | 24 | 12† | 11† |
| Summer Youth Employment | 18 | 9 | 14 | — | — | 10 |

## Mean wait

| Program | FY2021 | FY2022 | FY2023 | FY2024 | FY2025 | FY2026 |
|---|---:|---:|---:|---:|---:|---:|
| COMPASS | 9.0 | 22.0 | 40.9 | ≥8.3 | 9.8 | 1.0 |
| Discretionary | ≥143.8 | ≥127.3 | ≥115.2 | ≥102.2 | ≥95.2 | 63.0 |
| Neighborhood Development | 6.8 | — | 13.8 | ≥74.8 | — | 1.8 |
| Other | ≥32.8 | ≥54.2 | ≥43.1 | 34.8 | ≥20.6 | ≥11.7 |
| Summer Youth Employment | 18.0 | 11.2 | 14.0 | — | — | 11.7 |

## Number of contracts

| Program | FY2021 | FY2022 | FY2023 | FY2024 | FY2025 | FY2026 |
|---|---:|---:|---:|---:|---:|---:|
| COMPASS | 225 | 549 | 8 | 436 | 24 | 1 |
| Discretionary | 1,055 | 1,241 | 1,349 | 769 | 45 | 2 |
| Neighborhood Development | 187 | 0 | 77 | 5 | 0 | 69 |
| Other | 200 | 131 | 124 | 252 | 316 | 192 |
| Summer Youth Employment | 2 | 177 | 1 | 0 | 0 | 84 |


