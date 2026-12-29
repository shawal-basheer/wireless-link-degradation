# Guide for people and AI agents working on this project

Read this first. Details are in [docs/METHOD.md](docs/METHOD.md) and [docs/RESULTS.md](docs/RESULTS.md).

## Goal

Find out whether machine learning gives a useful early warning of wireless link degradation, beyond what simple PDR monitoring already gives. A high accuracy score is not the goal. Always predicting "no degradation" is already about 87% accurate on the test period.

## Current status

Done:
- Data cleaned and checked. The dataset is frozen.
- Two baselines scored on validation.
- Three models, each with two feature sets, trained and scored on validation.

Not done:
- The test data has not been scored by any baseline or model. Only its size, its share of degrading rows and its number of episodes per link have been looked at.
- How early the warnings come has not been measured. This should be done on validation, before the final test.
- Results per link have not been reported.

## Rules to keep

1. Do not run `--test` until every choice is final. Run it once, for baselines and models together.
2. Never use `near_short_event` as a model input. It looks one hour into the future. It is only for choosing rows.
3. Never use `node`, `window_start`, `prediction_time`, `split` or `label` as model inputs.
4. Never split the rows randomly. Neighbouring windows overlap in time, so a random split leaks information.
5. Learn medians and scales from the training rows only. The model pipeline already does this.
6. Compare models with the baseline at the same false alarm rate.
7. Do not republish the data. The authors' repository has no licence.

## Easy to misread

- "PDR" is the share of 30 packets received in one window, not a value from the original files.
- Every row starts with a healthy link. "The link stays as it is" would therefore never give a warning, so the persistence baseline here is "recent degradation": any of the last six windows (the current one plus five before it) below 21 of 30.
- An episode counts as caught if any of its rows got a warning, even a late one.
- A CCA value of 64 together with 70 retries is an error code, not a measurement.
- A missing RSSI value means the packet was lost. It must not be filled in as if it were a measurement.
- "Shared loss events" are moments when at least 9 of 11 nodes lost everything. Their cause is not known: it could be the gateway or interference near it.
- Validation scores are slightly optimistic, because settings and warning limits were chosen on the same data.

## Order of the scripts

| Step | Script | Reads | Writes | Time on 8 cores |
|---|---|---|---|---|
| 1 | `download_data.py` | the internet | `data_raw/` | several minutes |
| 2 | `clean_dataset.py` | `data_raw/` | `data_clean/` | about 25 s |
| 3 | `check_data.py` | `data_clean/` | nothing | about 20 s |
| 4 | `baselines.py` | `windows.csv` | `results/` | seconds |
| 5 | `train_models.py` | `windows.csv` | `models/`, `results/` | about 2 min |
| 6 | `check_models.py` | `windows.csv`, `models/` | nothing | about 30 s |

`data_raw/` and `data_clean/` are not in this repository. Steps 1 and 2 create them. After step 2, `check_data.py` should end with "All checks passed".
