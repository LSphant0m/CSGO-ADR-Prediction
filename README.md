# Predicting Professional CS:GO Player ADR

Can a player's recent performance and map-specific history predict how much damage they will deal on their next map? This project predicts **ADR (average damage per round)** for professional CS:GO players using only information available before each match, and tests whether statistical machine learning beats a simple 30-day-average baseline.

*PSTAT 131 (Statistical Machine Learning) final project, UC Santa Barbara, Fall 2026. Author: Leo (Yihang) Sun.*

## Key results

| Question | Answer |
| --- | --- |
| Best model | Gradient boosted trees |
| Out-of-sample gain (train Jan–Oct 2019, test Nov–Dec 2019) | RMSE 17.650 vs. 18.030 baseline: **2.11% lower** (95% match-level bootstrap CI: 1.79%–2.44%); MAE 13.874 vs. 14.178 |
| Stability over time | Every tuned model beat the baseline in all 7 months of an April–October expanding-window validation |
| Does map-specific history help? | Barely: removing it changed boosted-tree RMSE by about 0.03% (CI includes zero) |
| Who benefits most? | Players with few recent maps (Part A random-split test set): 4.47% RMSE improvement for players with 5–9 maps in the past 30 days vs. 0.90% for 20+ |
| Limits | R² is about 0.05, so most map-to-map variation in ADR remains unexplained |

The takeaway: recent form carries a small but consistent signal; map history adds almost nothing beyond it.

## Data

- Source: [CS:GO Professional Matches](https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches) (Kaggle, compiled from HLTV), `players.csv` only. The raw file is not included in this repo because of its size.
- Raw data: 383,317 rows × 101 columns in wide format (one row per player per match).
- Reshaped to one row per player per map, filtered to 2019, and cleaned: 148,432 records.
- Final modeling set: 106,889 player-map records (1,892 players, 6,935 matches), each with at least 5 earlier maps in the previous 30 days. Development: 87,496 (Jan–Oct); test: 19,393 (Nov–Dec).

## Method

1. **Features (10 historical predictors plus map).** 30-day rolling averages of ADR, rating, KAST and K/D; ADR variability; number of recent maps; map-specific ADR history; days since last match. Each uses only matches played **before** the match day, so there is no look-ahead.
2. **Models.** 30-day-average baseline, linear regression, elastic net, pruned decision tree, random forest and gradient boosted trees.
3. **Part A: random split.** 5-fold cross-validation grouped by match (all maps of a match stay together), with grid search tuning.
4. **Part B: predicting the future.** Re-tuned on Jan–Oct only, validated with a monthly expanding window (Apr–Oct), and scored once on the held-out Nov–Dec test set.
5. **Checks.** Automated leakage checks, an ablation study for map history, error by experience group, and bootstrap confidence intervals resampled by match.

## Files

All project files are in [`Leo_Sun_csgo_Project/`](Leo_Sun_csgo_Project/):

| File | Contents |
| --- | --- |
| [`PSTAT131_CSGO_Final_Report.Rmd`](Leo_Sun_csgo_Project/PSTAT131_CSGO_Final_Report.Rmd) / [`.html`](Leo_Sun_csgo_Project/PSTAT131_CSGO_Final_Report.html) | Full report: code, figures, results and discussion |
| [`01_prepare_data.R`](Leo_Sun_csgo_Project/01_prepare_data.R), [`02_models.R`](Leo_Sun_csgo_Project/02_models.R) | Data preparation and model scripts |
| [`PSTAT131_Codebook.docx`](Leo_Sun_csgo_Project/PSTAT131_Codebook.docx) | Definition of every variable in the final data set |
| `results/` | Saved model outputs (.rds) used by the report |

## Tools

R: tidyverse, rsample, recipes, glmnet, rpart, ranger, gbm; R Markdown.
