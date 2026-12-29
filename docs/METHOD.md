# Data and method

## Original data

There are 11 files, one per node, for 31 July to 10 November 2019. Each packet number is sent 3 times (repeats 0, 1, 2) with each of 3 modulations, so 9 transmissions about every 60.84 seconds. Each row is one packet number and repeat:

| Column | Meaning |
|---|---|
| `day`, `hour` | when it was received |
| `pkt_number` | 16-bit packet counter |
| `pkt_retry` | repeat: 0, 1 or 2 |
| `<modulation>_rssi` | received signal strength in dBm, blank if the packet was lost |
| `<modulation>_cca_rssi` | signal level measured by the channel check before sending |
| `<modulation>_cca_retries` | number of channel check tries |

## Problems found and what was done

| Problem | Amount | Solution |
|---|---|---|
| Counter restarts after 65535 | all files | Undone using the date |
| Blank times | 387,049 | Time rebuilt from the packet number |
| Wrong times (over 5 minutes off) | 5,816 | Same |
| Rows split in two at midnight | 5 | Merged; dropping one half would lose 7 measurements |
| Packets lost on all modulations have no row | 613,974 | Rows created and marked as lost |
| CCA 64 with 70 retries | 129,662 | Treated as an error code: value blanked, `cca_failed` = 1 |
| Long outages, no data from any node for 5 minutes or more | 17 events, 6,589 minutes | Windows touching them are not used |
| Short shared events, under 5 minutes | 307 events, 237 minutes | Kept and marked |

The original has 4,212,737 rows and the cleaned packets 4,826,706. Received measurements are 10,710,868 before and after, the same as in the paper.

**Rebuilt time.** Packets leave at a fixed interval, so a straight line is fitted per node to time against packet number, leaving out times far from it. The fit uses the whole period. A one-off comparison with a line fitted only up to the end of training changed no label and no split. It moved `hour_sin` and `hour_cos` by at most 0.0044 (one minute) and changed `near_short_event` in 2,223 rows. The full fit was kept because its times are more accurate. The script for that comparison is not included.

**Long outages.** In 16 of the 17, nothing at all was received, leaving out about 90 seconds at each edge. In the other, on 4 November, 7 packets came through from 2 nodes. Links were also poor around the outages that afternoon, so interference is possible there.

**Shared event rule.** The limit of 9 nodes is a choice. With 8 to 11 nodes, the long outages stay at 16 or 17 events and 6,578 to 6,595 minutes. The short events vary more, from 389 events (8 nodes) to 118 (11 nodes).

## Cleaned packets: `data_clean/packets_<node>.csv`

One row per packet number and repeat, including lost ones: `packet`, `repeat`, `time`, then for each modulation `received`, `rssi`, `cca`, `cca_retries`, `cca_failed`, `cca_high`, and finally `shared_event` (0 none, 1 long outage, 2 short event). `cca_high` marks channel checks at or above the paper's limit: FSK -94, OQPSK -93, OFDM -91 dBm.

## Windows: `data_clean/windows.csv`

One row per link and window of 10 packet numbers (30 packets, about 10 minutes 8 seconds). A link is one node with one modulation, so there are 33.

A row is kept if the link is healthy now (at least 24 of 30 received) and its past hour and next hour are complete and free of long outages.

**Label.** 1 if any of the next 6 windows has fewer than 21 of 30 received, otherwise 0.

**Model inputs: `modulation` and these 24 columns**

| Column | Meaning |
|---|---|
| `pdr` | share of the 30 packets received in the current window |
| `pdr_repeat1` to `3` | the same for each repeat |
| `longest_loss` | longest run of lost packets |
| `pdr_lag1` to `5` | `pdr` 1 to 5 windows earlier |
| `pdr_mean_1h`, `pdr_min_1h`, `pdr_std_1h` | over the current window and the 5 before it |
| `pdr_change_1h` | `pdr` minus `pdr_lag5` |
| `rssi_mean`, `rssi_std` | signal strength of the received packets |
| `rssi_change` | difference from the previous window |
| `rssi_vs_last_24h` | difference from the mean of the previous 142 windows |
| `cca_mean`, `cca_retries_mean` | channel check averages, without error codes |
| `cca_failed`, `cca_high` | number of packets with an error code, or with a high level |
| `hour_sin`, `hour_cos` | time of day as a circle |

**Not model inputs**

| Column | Meaning |
|---|---|
| `node` | left out so that models learn link behaviour, not which node it is |
| `window_start`, `prediction_time` | start and end of the window; the prediction is made at its end |
| `label` | the target |
| `near_short_event` | 1 if a short event touches the past hour, the current window or the next hour. Looks into the future |
| `split` | train, val or test |

**Missing values.** 42 rows. `rssi_vs_last_24h` (34 rows) has too little history at the start of the dataset or after the two-day August outage. `rssi_change` (8 rows) has a previous window with nothing received. They are filled with the training median.

## Split

By `prediction_time`, with a 3 hour gap before validation and before test so that no label or past hour crosses the border.

| Split | Period | Rows | Degrading | Rows without short events | Degrading |
|---|---|---|---|---|---|
| train | to 10 October | 199,850 | 7.82% | 185,041 | 6.48% |
| val | 11 to 26 October | 44,928 | 7.07% | 42,646 | 6.67% |
| test | from 27 October | 33,770 | 12.84% | 29,476 | 9.11% |

## Why all rows are the main experiment

Leaving out rows near short events removes 5,655 degrading rows. When the event packets themselves are ignored, 3,319 of those still degrade, so leaving them out also hides real degradation. In real use, nobody knows in advance that an event is coming. The version without short events is a comparison only. These two counts include rows in the gaps between splits.

## Baselines

1. **Recent degradation:** warn if any of the last six windows (current plus five before it) had fewer than 21 of 30 received.
2. **Current PDR:** warn if the current window received 26 or fewer of 30. The limit gave the best F1 on validation.

## Models

Logistic Regression, Random Forest and gradient boosting (scikit-learn). Each is trained with PDR columns only and with all features; `modulation` is in both. Settings are chosen by average precision on validation. The warning limit gives the same false alarm rate as the current PDR baseline.

## Episodes

Degrading rows of one link belong to the same episode if they start at most six windows apart (about 61 minutes). An episode is caught if at least one of its rows got a warning. A link should have at least 10 test episodes to be reported on its own. With all rows, three do not: 5563 OFDM (1), 630a OFDM (1) and 5653 FSK (8).

## Checks

`check_data.py` recalculates every delivery ratio and label from the packet files, checks the timing of every row, and replaces the future with random values to confirm that no feature changes. The future does decide which rows are kept, because the next hour must be complete.
