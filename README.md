# Survival analysis of heart failure patients

Project 6 asked "who dies". This one asks "when", using the follow-up time properly. Kaplan-Meier curves, log-rank tests and a Cox proportional hazards model, all written from scratch with numpy and scipy (no lifelines, no statsmodels).

## Data

UCI Heart Failure Clinical Records: 299 patients, 96 deaths, median follow-up 115 days. https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records . File in `data/`. Patients still alive at the end of follow-up are treated as censored.

## Results

Survival at 100 days and log-rank test, by group (`data/logrank_tests.csv`):

| Split | Group A | Group B | Survival at 100 days (A / B) | p-value |
|---|---|---|---|---|
| Ejection fraction | below 30% (n=59) | 30% or more (n=240) | 53% / 81% | 3e-9 |
| Serum creatinine | above 1.5 (n=67) | 1.5 or below (n=232) | 54% / 81% | 3e-10 |
| Age | 65 or older (n=115) | younger (n=184) | 64% / 82% | 3e-4 |
| Anaemia | yes (n=129) | no (n=170) | 71% / 78% | 0.10 |
| Diabetes | yes (n=125) | no (n=174) | 75% / 75% | 0.84 |

Cox model, hazard ratio per 1 standard deviation (`data/cox_model.csv`):

- Age 1.73 (1.39 to 2.15), serum creatinine 1.38 (1.20 to 1.59), ejection fraction 0.56 (0.44 to 0.72). These three are the clear ones.
- Anaemia, high blood pressure and creatine phosphokinase come out around 1.25 with p between 0.02 and 0.04. With 11 variables tested at once I would treat those as weak.
- Diabetes, smoking, platelets and sex show nothing.
- Concordance index: 0.74 on the training data, 0.71 in 5-fold cross-validation (repeated 5 times). So it ranks patients by risk decently, not perfectly.

![km](figures/km_curves.png)
![cox](figures/cox_forest.png)

## Limits

- Small cohort from one place. 96 events is on the low side for 11 variables.
- Cutoffs (EF 30%, creatinine 1.5, age 65) were chosen by me from common clinical thresholds, not tuned on this data.
- I did a rough check of the proportional hazards assumption: the EF below 30% group has more deaths than expected both in the first 100 days (27 observed vs 13 expected) and after day 100 (11 vs 3.2). The effect looks present throughout, but I did not run a formal Schoenfeld test.
- Hazard ratios are associations, not causal effects.
- Cox implementation uses Breslow handling of ties and Newton-Raphson. I did not compare it against lifelines or R, so treat the third decimal with care.

## Run it

```
pip install numpy pandas scipy matplotlib
python src/analyze.py
```
