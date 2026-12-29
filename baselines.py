"""
Two simple baselines for predicting link degradation. Any ML model has to beat these.

1. Recent degradation: warn if the link was degraded in any of the last six windows
   (the current one plus the five before it).
2. Current PDR: warn if the link received only a few packets in the current window.
   "A few" is a limit chosen on the validation data.

Input:   data_clean/windows.csv
Output:  results/baselines_validation.csv     (and baselines_test.csv, see below)

Run:     python baselines.py                  validation only
         python baselines.py --test           also the test data; only once, at the very end
"""

import sys
from pathlib import Path

import pandas as pd

RESULTS = Path("results")
SENT = 30                                   # packets sent per link in each window
HEALTHY = 24                                # every row in the table received at least this many
DEGRADED = 21                               # fewer than this many received = degraded
WINDOWS_PER_DAY = 142                       # windows of about 10 minutes in 24 hours
EPISODE_GAP = pd.Timedelta(minutes=62)      # just over six windows (61 minutes)


def load_windows():
    """Read the table and turn the delivery ratios back into whole packet counts."""
    rows = pd.read_csv("data_clean/windows.csv", dtype={"node": str},
                       parse_dates=["window_start", "prediction_time"])
    rows["received_now"] = (rows["pdr"] * SENT).round().astype(int)
    rows["received_lowest"] = (rows["pdr_min_1h"] * SENT).round().astype(int)
    return rows


def number_episodes(rows):
    """Give every degrading row the number of its episode.

    Degrading rows of one link belong to the same episode if they start at most six
    windows apart, because each label looks six windows ahead.
    """
    bad = rows[rows["label"] == 1].sort_values(["node", "modulation", "window_start"])
    gap = bad.groupby(["node", "modulation"])["window_start"].diff()
    is_new = gap.isna() | (gap > EPISODE_GAP)       # the first row of a link has no gap
    return is_new.cumsum()


def score(rows, warning):
    """Compare warnings (True or False for each row) with what really happened."""
    degraded = rows["label"] == 1
    hits = int((warning & degraded).sum())
    false_alarms = int((warning & ~degraded).sum())
    missed = int((~warning & degraded).sum())

    precision = hits / (hits + false_alarms) if hits + false_alarms else 0.0
    recall = hits / (hits + missed)
    f1 = 2 * hits / (2 * hits + false_alarms + missed)

    # An episode is caught if at least one of its rows got a warning.
    episode = number_episodes(rows)
    caught = warning[episode.index].groupby(episode).any()

    return {
        "precision": precision,                             # share of warnings that were right
        "recall": recall,                                   # share of degrading rows found
        "f1": f1,                                           # one number balancing the two
        "false_alarm_rate": false_alarms / (~degraded).sum(),   # share of good rows warned on
        "false_alarms_per_day": false_alarms / len(rows) * WINDOWS_PER_DAY,     # for one link
        "hits": hits,
        "false_alarms": false_alarms,
        "missed": missed,
        "episodes": len(caught),
        "episodes_missed": int((~caught).sum()),
    }


def recent_degradation(rows):
    return rows["received_lowest"] < DEGRADED


def current_pdr(rows, limit):
    return rows["received_now"] <= limit


def choose_limit(validation):
    """Try every possible limit and return the one with the best F1, plus the full list."""
    # 30 is left out because it would warn on every single row.
    tried = pd.DataFrame({limit: score(validation, current_pdr(validation, limit))
                          for limit in range(HEALTHY, SENT)}).T
    return int(tried["f1"].idxmax()), tried


def evaluate(rows, limit):
    """Score both baselines on all rows, and again without the short shared events."""
    results = []
    for name, part in [("all rows", rows),
                       ("without short events", rows[rows["near_short_event"] == 0])]:
        for baseline, warning in [("recent degradation", recent_degradation(part)),
                                  (f"current PDR, {limit} or fewer", current_pdr(part, limit))]:
            results.append({"rows": name, "baseline": baseline, **score(part, warning)})
    return pd.DataFrame(results)


def main():
    rows = load_windows()
    validation = rows[rows["split"] == "val"]

    # The limit is chosen once, on all validation rows, and then used everywhere.
    limit, tried = choose_limit(validation)
    print("Current PDR baseline: every limit, on validation")
    print(tried.round(3).to_string())
    print(f"\nBest F1 at {limit} or fewer of {SENT} received")

    splits = {"validation": validation}
    if "--test" in sys.argv:
        splits["test"] = rows[rows["split"] == "test"]

    RESULTS.mkdir(exist_ok=True)
    for name, part in splits.items():
        results = evaluate(part, limit)
        results.to_csv(RESULTS / f"baselines_{name}.csv", index=False)
        print(f"\nResults on {name}")
        print(results.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
