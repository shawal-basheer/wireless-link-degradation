# Results

Everything here is on validation (44,928 rows, 16 days, 3,177 degrading rows, 763 episodes). The test data has not been scored. Settings and warning limits were chosen on this same data, so expect somewhat lower results on test, which is also a harder period.

Full tables: `results/baselines_validation.csv` and `results/models_validation.csv`.

## All rows

| Method | Precision | Recall | F1 | False alarm rate | Episodes missed | Average precision |
|---|---|---|---|---|---|---|
| Recent degradation baseline | 44.9% | 38.4% | 0.414 | 3.6% | 283 | |
| Current PDR baseline | 44.0% | 43.0% | 0.435 | 4.2% | 157 | 0.314 |
| Logistic Regression, PDR only | 46.5% | 47.5% | 0.470 | 4.2% | 181 | 0.428 |
| Random Forest, PDR only | 46.6% | 47.7% | 0.471 | 4.2% | 178 | 0.459 |
| Gradient boosting, PDR only | 46.9% | 48.2% | 0.475 | 4.2% | 170 | 0.458 |
| Logistic Regression, all features | 47.3% | 49.1% | 0.482 | 4.2% | 174 | 0.446 |
| Random Forest, all features | 47.7% | 49.9% | 0.488 | 4.2% | 166 | 0.487 |
| Gradient boosting, all features | 47.9% | 50.4% | 0.491 | 4.2% | 148 | 0.494 |

A false alarm rate of 4.2% is about 5.5 false alarms per link per 24 hours of watched time. Random guessing would have an average precision of about 0.07.

## Without rows near short events

The models are the same ones, trained on all rows.

| Method | Precision | Recall | False alarm rate |
|---|---|---|---|
| Current PDR baseline | 44.2% | 43.0% | 3.9% |
| Gradient boosting, all features | 49.4% | 49.7% | 3.6% |

## What the results say

- Machine learning beats the simple rules, but modestly: 50.4% against 43.0% recall at the same false alarm rate.
- Most of the gain, about 5 points, comes from using the PDR history better. Signal strength, channel checks and time of day add about 2 points together.
- Episodes improve much less. Only gradient boosting with all features misses fewer episodes than the current PDR baseline (148 against 157). The other five models miss more.
- Logistic Regression with all features is about 1 point behind the best model at a very small size. That gap is within the uncertainty.

## How sure is the gain

Recall gain when the 16 validation days are resampled 400 times (`check_models.py`):

| Comparison | Low | Middle | High |
|---|---|---|---|
| Gradient boosting, all features, minus baseline | 4.9 | 7.2 | 9.7 |
| Gradient boosting, PDR only, minus baseline | 1.9 | 5.0 | 8.7 |
| Logistic Regression, PDR only, minus baseline | 0.4 | 4.6 | 8.2 |
| Logistic Regression, all features, minus baseline | 1.4 | 5.8 | 9.7 |
| Gradient boosting: all features minus PDR only | 0.2 | 2.1 | 3.9 |
| Gradient boosting minus Logistic Regression, all features | -1.2 | 1.5 | 4.3 |

Values are percentage points; 95% of the samples lie between low and high. This does not include the optimism from choosing settings on the same data.

## Leaving rows out of training and scoring

Average precision of gradient boosting with all features: 0.494 as saved, 0.495 without the 42 rows with missing values, 0.503 without rows near short events. The last one is scored on different rows, so compare it with 0.495, the saved model on those same rows.

## Not measured yet

- How many minutes before the drop the first warning comes.
- Results per link.
- Anything on test.
