"""
Check data_clean/ without trusting clean_dataset.py's own label and timing code.

1. Every row of windows.csv: recalculate the delivery ratio and the label from the packet files.
2. Every row: the features end before the prediction time and the label starts after it.
3. Future information: replace everything after a chosen date with random values, build the
   features again and confirm that no feature from before that date changes.

Run after clean_dataset.py:   python check_data.py
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from clean_dataset import CLEAN, DEGRADED, FUTURE, MODS, NODES, SENT, make_windows

PAPER_TOTAL = 10_710_868                    # received measurements reported in the paper
CUTS = ["2019-09-15 15:40", "2019-10-18 03:20", "2019-11-03 12:00"]
NOT_FEATURES = ["node", "modulation", "window_start", "prediction_time",
                "label", "near_short_event", "split"]


def check_node(node):
    packets = pd.read_csv(CLEAN / f"packets_{node}.csv", parse_dates=["time"])
    rows = pd.read_csv(CLEAN / "windows.csv", dtype={"node": str},
                       parse_dates=["window_start", "prediction_time"])
    rows = rows[rows["node"] == node]
    times = packets["time"].to_numpy()
    second = np.timedelta64(1, "s")
    result = {"node": node, "rows": len(rows), "wrong_pdr": 0, "wrong_label": 0, "wrong_time": 0,
              "received": int(packets[[f"{m}_received" for m in MODS]].sum().sum())}

    for m in MODS:
        link = rows[rows["modulation"] == m]
        received = packets[f"{m}_received"].to_numpy()
        # Position of the first packet of the window. Saved packet times have no fractions.
        first = np.searchsorted(times, link["window_start"].dt.floor("s").to_numpy())
        now = received[first[:, None] + np.arange(SENT)].sum(axis=1)
        later = received[first[:, None] + SENT + np.arange(SENT * FUTURE)]
        lowest = later.reshape(len(link), FUTURE, SENT).sum(axis=2).min(axis=1)
        predicted_at = link["prediction_time"].to_numpy()
        result["wrong_pdr"] += int((np.abs(now / SENT - link["pdr"]) > 1e-9).sum())
        result["wrong_label"] += int(((lowest < DEGRADED) != link["label"]).sum())
        result["wrong_time"] += int(((times[first + SENT - 1] >= predicted_at)
                                     | (times[first + SENT] < predicted_at - second)).sum())

    before = make_windows(node, packets)
    features = [c for c in before.columns if c not in NOT_FEATURES]
    random = np.random.default_rng(0)
    result["features_changed_by_future"] = 0
    for cut in map(pd.Timestamp, CUTS):
        changed = packets.copy()
        future = (changed["time"] >= cut).to_numpy()
        for column in changed.columns.drop(["packet", "repeat", "time", "shared_event"]):
            values = changed[column].to_numpy(dtype=float).copy()
            values[future] = (random.integers(0, 2, future.sum()) if "received" in column
                              else random.normal(-60, 20, future.sum()))
            changed[column] = values
        both = before[before["prediction_time"] <= cut].merge(
            make_windows(node, changed), on=["modulation", "window_start"], suffixes=("", "_new"))
        same = np.isclose(both[features].to_numpy(float),
                          both[[f + "_new" for f in features]].to_numpy(float),
                          atol=1e-9, equal_nan=True)
        result["features_changed_by_future"] += int((~same).sum())
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        report = pd.DataFrame(pool.map(check_node, NODES)).set_index("node")
    print(report.to_string())
    total = report["received"].sum()
    problems = report.drop(columns=["rows", "received"]).sum().sum()
    print(f"\nReceived measurements: {total:,} (paper: {PAPER_TOTAL:,})")
    print("All checks passed" if problems == 0 and total == PAPER_TOTAL else "PROBLEMS FOUND")
