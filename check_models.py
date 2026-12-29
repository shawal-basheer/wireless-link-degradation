"""
Extra checks of the saved models, on validation only.

1. How sure is the gain over the baseline? Resample whole days, because neighbouring windows
   are alike, and compare recall at the same number of false alarms.
2. Does the best model change if rows with missing values, or rows near short shared events,
   are left out of both training and scoring?

Run after train_models.py:   python check_models.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from baselines import choose_limit, current_pdr, load_windows
from train_models import FEATURE_SETS, build, model_file, risk

SAMPLES = 400
BEST = ("gradient boosting", "all features")
COMPARE = [BEST, ("gradient boosting", "pdr only"),
           ("logistic regression", "pdr only"), ("logistic regression", "all features")]


def recall_at(risks, label, false_alarms):
    """Recall when the limit is set so that this many good rows get a warning."""
    limit = np.sort(risks[label == 0])[::-1][false_alarms]
    return (risks[label == 1] > limit).mean()


def resample_days(validation, risks, warning):
    label = validation["label"].to_numpy()
    day = validation["prediction_time"].dt.date.to_numpy()
    days = np.unique(day)
    rows_of = {d: np.where(day == d)[0] for d in days}
    random = np.random.default_rng(0)
    gains = []
    for _ in range(SAMPLES):
        pick = np.concatenate([rows_of[d] for d in random.choice(days, len(days))])
        y, w = label[pick], warning[pick]
        false_alarms = int((w & (y == 0)).sum())
        recall = {k: recall_at(r[pick], y, false_alarms) for k, r in risks.items()}
        gain = {f"{' '.join(k)} minus baseline": r - w[y == 1].mean() for k, r in recall.items()}
        gain["best model minus the same model with pdr only"] = recall[BEST] - recall[COMPARE[1]]
        gain["best model minus logistic regression all features"] = recall[BEST] - recall[COMPARE[3]]
        gains.append(gain)
    table = pd.DataFrame(gains).quantile([0.025, 0.5, 0.975]).T
    table.columns = ["low", "middle", "high"]
    print(f"Recall gain over {SAMPLES} samples of {len(days)} days (95% of samples lie between "
          "low and high)")
    print(table.round(3).to_string())


def main():
    rows = load_windows()
    train, validation = rows[rows["split"] == "train"], rows[rows["split"] == "val"]
    pdr_limit, _ = choose_limit(validation)
    saved = {key: joblib.load(model_file(*key))["model"] for key in COMPARE}
    resample_days(validation, {k: risk(m, validation).to_numpy() for k, m in saved.items()},
                  current_pdr(validation, pdr_limit).to_numpy())

    features = FEATURE_SETS[BEST[1]]
    settings = saved[BEST][-1]
    print("\nAverage precision of the best model on validation")
    print("as saved, all rows:                      "
          f"{average_precision_score(validation['label'], risk(saved[BEST], validation)):.4f}")
    for name, keep in [("without rows with missing values:", rows[features].notna().all(axis=1)),
                       ("without rows near short events:", rows["near_short_event"] == 0)]:
        t, v = train[keep[train.index]], validation[keep[validation.index]]
        model = build(clone(settings), features).fit(t, t["label"])
        print(f"{name:40} {average_precision_score(v['label'], risk(model, v)):.4f}")


if __name__ == "__main__":
    main()
