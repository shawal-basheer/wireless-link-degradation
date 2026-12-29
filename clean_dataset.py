"""
Clean the IEEE 802.15.4g SUN dataset and build a table for predicting link degradation.

Data:  https://github.com/wine-uoc/wisun_traces
Paper: https://www.mdpi.com/2306-5729/5/3/64

Input:   data_raw/data_<node>.csv           the 11 original files, never changed
Output:  data_clean/packets_<node>.csv      one row per packet and repeat, lost ones included
         data_clean/windows.csv             one row per link and window: features, label, split

A "link" is one node using one modulation, so there are 11 x 3 = 33 links.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data_raw")
CLEAN = Path("data_clean")

NODES = ["5653", "55ad", "55e4", "5599", "55dd", "5565",
         "560b", "5632", "55b3", "5563", "630a"]
MODS = ["fsk", "oqpsk", "ofdm"]
START = pd.Timestamp("2019-07-31")          # first day in the dataset

# Cleaning settings
ROLLOVER = 65536                            # the 16-bit packet counter restarts after 65535
PACKETS_PER_DAY = 1420.1                    # one packet number every 60.84 seconds
CCA_ERROR, RETRY_ERROR = 64, 70             # this pair is an error code, not a measurement
CCA_LIMIT = {"fsk": -94, "oqpsk": -93, "ofdm": -91}   # dBm, from the paper
SHARED_NODES = 9                            # this many of the 11 nodes silent = a shared event
CHECK_EVERY = 10                            # look for shared events every 10 seconds
LONG_OUTAGE = 300                           # seconds; shorter shared events are "short"

# Window and label settings. Counts are used instead of percentages to avoid rounding errors.
WINDOW = 10                                 # packet numbers per window, about 10 minutes
SENT = WINDOW * 3                           # packets sent per link per window (3 repeats)
HISTORY = 6                                 # windows the model can look back on, about 1 hour
FUTURE = 6                                  # windows we predict over, about 1 hour
HEALTHY = 24                                # 24 of 30 received = 80 percent
DEGRADED = 21                               # fewer than 21 of 30 received = below 70 percent
DAY_WINDOWS = 142                           # windows in about 24 hours

# Split by date, never randomly
VAL_START = pd.Timestamp("2019-10-11")
TEST_START = pd.Timestamp("2019-10-27")
GAP = pd.Timedelta(hours=3)                 # 1 hour of label, 1 hour of history, 1 hour spare


def clean_node(node):
    """Clean one file. Returns the full packet table and a few counts for the report."""
    df = pd.read_csv(RAW / f"data_{node}.csv", index_col=0, dtype={"hour": "str"})
    counts = {"node": node, "raw_rows": len(df)}
    counts["raw_received"] = int(df[[f"{m}_rssi" for m in MODS]].notna().sum().sum())

    # 1. Undo the counter rollover.
    # The day tells us roughly how many packets were sent so far. The real number is the
    # counter plus however many times 65536 brings it closest to that estimate.
    day_number = (pd.to_datetime(df["day"]) - START).dt.days
    expected = df["pkt_number"].iloc[0] + day_number * PACKETS_PER_DAY + PACKETS_PER_DAY / 2
    rollovers = ((expected - df["pkt_number"]) / ROLLOVER).round().astype(int)
    df["packet"] = df["pkt_number"] + rollovers * ROLLOVER
    df = df.rename(columns={"pkt_retry": "repeat"})

    # 2. Rebuild the time from the packet number.
    # Packets leave at a fixed interval, so time against packet number is a straight line.
    # Fit it to all recorded times, then fit again without the times that are far off it.
    recorded = pd.to_datetime(df["day"] + " " + df["hour"])      # blank hours become NaT
    seconds = (recorded - START).dt.total_seconds()
    first_packet = df["packet"].iloc[0]
    position = df["packet"] - first_packet                       # small numbers fit better
    good = seconds.notna()
    for minutes_allowed in (60, 10, 5):
        interval, offset = np.polyfit(position[good], seconds[good], 1)
        error = (seconds - (offset + position * interval)).abs()
        good = error <= minutes_allowed * 60                     # blank times count as not good
    interval, offset = np.polyfit(position[good], seconds[good], 1)
    error = (seconds - (offset + position * interval)).abs()
    counts["blank_times"] = int(seconds.isna().sum())
    counts["wrong_times"] = int((error > 300).sum())
    counts["interval_s"] = round(interval, 4)
    counts["time_error_s"] = round(error.median(), 1)

    # 3. Merge rows that were split at midnight and create the rows that are absent.
    # When a repeat was received across midnight, the original file has one row for each day,
    # each holding different modulations. first() takes the known value for every column.
    counts["split_rows"] = int(df.duplicated(["packet", "repeat"]).sum())
    df = df.groupby(["packet", "repeat"]).first()                # also sorts by packet, repeat
    packets = range(df.index[0][0], df.index[-1][0] + 1)
    every_slot = pd.MultiIndex.from_product([packets, range(3)], names=["packet", "repeat"])
    counts["absent_rows"] = len(every_slot) - len(df)
    df = df.reindex(every_slot)

    # 4. Build the clean columns.
    out = pd.DataFrame(index=every_slot)
    position = every_slot.get_level_values("packet") - first_packet
    out["time"] = START + pd.to_timedelta(offset + position * interval, unit="s")
    counts["cca_errors"] = 0
    for m in MODS:
        cca, retries = df[f"{m}_cca_rssi"], df[f"{m}_cca_retries"]
        error = (cca == CCA_ERROR) & (retries == RETRY_ERROR)
        counts["cca_errors"] += int(error.sum())
        out[f"{m}_received"] = df[f"{m}_rssi"].notna().astype("int8")
        out[f"{m}_rssi"] = df[f"{m}_rssi"]
        out[f"{m}_cca"] = cca.mask(error)
        out[f"{m}_cca_retries"] = retries.mask(error)
        out[f"{m}_cca_failed"] = error.astype("int8")
        out[f"{m}_cca_high"] = ((cca >= CCA_LIMIT[m]) & ~error).astype("int8")
    counts["clean_received"] = int(out[[f"{m}_received" for m in MODS]].sum().sum())
    assert counts["clean_received"] == counts["raw_received"], f"{node}: lost measurements"
    return out.reset_index(), counts


def seconds_of(table):
    """Send time of each packet number in seconds since the start (one value per 3 repeats)."""
    return (table["time"].iloc[::3] - START).dt.total_seconds().to_numpy()


def nearest_packet(moments, sent):
    """For each moment, the position of the packet this node sent closest to it."""
    interval = (sent[-1] - sent[0]) / (len(sent) - 1)
    return np.round((moments - sent[0]) / interval).astype(int).clip(0, len(sent) - 1)


def find_shared_events(tables):
    """Find moments when at least 9 of the 11 nodes lost a whole packet number together.

    One node losing everything is a bad link. Nearly all nodes losing everything at once
    points to a shared cause, such as the gateway being down or interference close to it.
    The node clocks drift apart, so we check every 10 seconds instead of once per packet.
    Returns the moments, and the event at each: 0 = none, 1 = long outage, 2 = short event.
    """
    times = [seconds_of(t) for t in tables]
    moments = np.arange(min(s[0] for s in times), max(s[-1] for s in times), CHECK_EVERY)

    silent_nodes = np.zeros(len(moments), dtype=int)
    for t, sent in zip(tables, times):
        received = t[[f"{m}_received" for m in MODS]].to_numpy().reshape(len(sent), 9)
        lost_all = received.sum(axis=1) == 0                     # all 9 transmissions lost
        silent_nodes += lost_all[nearest_packet(moments, sent)]

    shared = pd.Series(silent_nodes >= SHARED_NODES)
    run = (shared != shared.shift()).cumsum()                    # number each run of equal values
    seconds = shared.groupby(run).transform("size") * CHECK_EVERY
    event = np.where(~shared, 0, np.where(seconds >= LONG_OUTAGE, 1, 2))
    return moments, event


def window_mean(values):
    """Mean of the known values in each window, or NaN if there are none."""
    known = (~np.isnan(values)).sum(axis=1)
    total = np.nansum(values, axis=1)
    return np.divide(total, known, out=np.full(len(values), np.nan), where=known > 0)


def longest_loss(received):
    """Longest run of lost packets in a row inside each window."""
    run = np.zeros(len(received), dtype=int)
    longest = run.copy()
    for step in range(received.shape[1]):
        run = np.where(received[:, step] == 1, 0, run + 1)
        longest = np.maximum(longest, run)
    return longest


def make_windows(node, table):
    """Turn one node's packets into windows with features, label and split."""
    count = len(table) // SENT
    table = table.iloc[:count * SENT]       # drop the unfinished window at the end

    def grid(column):                       # one line per window, 30 packets across
        return table[column].to_numpy(dtype=float).reshape(count, SENT)

    # The model needs the whole window, so it can only predict once the window has ended.
    window_start = table["time"].iloc[::SENT].reset_index(drop=True)
    window_length = table["time"].iloc[SENT] - table["time"].iloc[0]
    prediction_time = window_start + window_length

    usable = pd.Series((grid("shared_event") != 1).all(axis=1))  # no long outage inside
    short_event = pd.Series((grid("shared_event") == 2).any(axis=1)).astype(int)
    # Does a short event touch the history, the current window or the hour being predicted?
    near_short_event = pd.concat(
        [short_event.shift(step) for step in range(-FUTURE, HISTORY)], axis=1).max(axis=1)
    links = []

    for m in MODS:
        received = grid(f"{m}_received")
        w = pd.DataFrame({"node": node, "modulation": m,
                          "window_start": window_start, "prediction_time": prediction_time})

        # Features from the current window. Windows touched by a long outage become NaN.
        got = pd.Series(received.sum(axis=1)).where(usable)
        w["pdr"] = got / SENT
        for r in range(3):
            w[f"pdr_repeat{r + 1}"] = received[:, r::3].mean(axis=1)
        w["longest_loss"] = longest_loss(received)
        rssi = grid(f"{m}_rssi")
        w["rssi_mean"] = window_mean(rssi)
        w["rssi_std"] = np.sqrt(window_mean((rssi - w["rssi_mean"].to_numpy()[:, None]) ** 2))
        w["cca_mean"] = window_mean(grid(f"{m}_cca"))
        w["cca_retries_mean"] = window_mean(grid(f"{m}_cca_retries"))
        w["cca_failed"] = grid(f"{m}_cca_failed").sum(axis=1)
        w["cca_high"] = grid(f"{m}_cca_high").sum(axis=1)

        # Features from the past. shift and rolling only ever look backwards here.
        for lag in range(1, HISTORY):
            w[f"pdr_lag{lag}"] = w["pdr"].shift(lag)
        w["pdr_mean_1h"] = w["pdr"].rolling(HISTORY).mean()
        w["pdr_min_1h"] = w["pdr"].rolling(HISTORY).min()
        w["pdr_std_1h"] = w["pdr"].rolling(HISTORY).std()
        w["pdr_change_1h"] = w["pdr"] - w[f"pdr_lag{HISTORY - 1}"]
        w["rssi_change"] = w["rssi_mean"] - w["rssi_mean"].shift(1)
        usual_rssi = w["rssi_mean"].shift(1).rolling(DAY_WINDOWS, min_periods=HISTORY).mean()
        w["rssi_vs_last_24h"] = w["rssi_mean"] - usual_rssi

        # Time of day as a circle, so 23:59 and 00:00 are close together.
        hour = prediction_time.dt.hour + prediction_time.dt.minute / 60
        angle = 2 * np.pi * hour / 24
        w["hour_sin"], w["hour_cos"] = np.sin(angle), np.cos(angle)

        # Label: does any of the next 6 windows fall below 70 percent?
        future = pd.concat([got.shift(-step) for step in range(1, FUTURE + 1)], axis=1)
        w["label"] = (future.min(axis=1) < DEGRADED).astype(int)

        # Main experiment: use rows where this is 0. Comparison: use all rows.
        w["near_short_event"] = near_short_event.astype(int)

        # Keep windows that are healthy now, with complete history and complete future.
        keep = (got >= HEALTHY) & w["pdr_mean_1h"].notna() & future.notna().all(axis=1)
        links.append(w[keep])

    w = pd.concat(links)

    # Split by date, leaving a gap before validation and before test.
    w["split"] = "train"
    w.loc[w["prediction_time"] >= VAL_START - GAP, "split"] = "gap"
    w.loc[w["prediction_time"] >= VAL_START, "split"] = "val"
    w.loc[w["prediction_time"] >= TEST_START - GAP, "split"] = "gap"
    w.loc[w["prediction_time"] >= TEST_START, "split"] = "test"
    return w[w["split"] != "gap"]


def finish_node(node, table, moments, event):
    """Mark shared events, save the clean packets and return the windows."""
    sent = seconds_of(table)
    nearest = nearest_packet(moments, sent)
    packet_event = np.zeros(len(sent), dtype="int8")
    packet_event[nearest[event == 2]] = 2
    packet_event[nearest[event == 1]] = 1                        # a long outage takes priority
    table["shared_event"] = np.repeat(packet_event, 3)           # 3 repeats per packet number
    saved = table.assign(time=table["time"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    saved.to_csv(CLEAN / f"packets_{node}.csv", index=False)
    return make_windows(node, table)


def main():
    CLEAN.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:      # four files at a time
        tables, counts = zip(*pool.map(clean_node, NODES))
        moments, event = find_shared_events(tables)
        windows = pd.concat(pool.map(finish_node, NODES, tables,
                                     [moments] * len(NODES), [event] * len(NODES)))
    windows.to_csv(CLEAN / "windows.csv", index=False)

    report = pd.DataFrame(counts).set_index("node")
    print(report.to_string())
    print("\nTotals")
    print(report.drop(columns=["interval_s", "time_error_s"]).sum().to_string())
    for name, code in [("long outages", 1), ("short shared events", 2)]:
        is_event = event == code
        starts = is_event & ~np.r_[False, is_event[:-1]]
        minutes = is_event.sum() * CHECK_EVERY / 60
        print(f"\n{name}: {starts.sum()} events, {minutes:.0f} minutes in total")
    main_rows = windows[windows["near_short_event"] == 0]
    for name, rows in [("All rows", windows), ("Main experiment, no short events", main_rows)]:
        print(f"\n{name}: windows per split, and share that degrades")
        print(rows.groupby("split")["label"].agg(["size", "sum", "mean"]).round(4).to_string())


if __name__ == "__main__":
    main()
