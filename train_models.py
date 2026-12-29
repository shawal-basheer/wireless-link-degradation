"""
Train three models to predict link degradation and compare them with the baselines.

Each model is trained twice:
  "pdr only"      only what simple delivery ratio monitoring can see, plus the modulation
  "all features"  the same, plus signal strength, channel checks and time of day
The difference between the two shows whether the extra measurements help.

Input:   data_clean/windows.csv
Output:  models/<model>_<features>.joblib     the trained models and their risk limits
         results/models_validation.csv        (and models_test.csv, see below)

Run:     python train_models.py               train, tune and score on validation
         python train_models.py --test        score the saved models on the test data, without
                                              training again; only once, at the very end

joblib files can run code when they are opened, so only open model files you made yourself.
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baselines import RESULTS, choose_limit, current_pdr, load_windows, score

MODELS = Path("models")
SEED = 1                                    # makes every run give the same result

PDR_FEATURES = ["pdr", "pdr_repeat1", "pdr_repeat2", "pdr_repeat3", "longest_loss",
                "pdr_lag1", "pdr_lag2", "pdr_lag3", "pdr_lag4", "pdr_lag5",
                "pdr_mean_1h", "pdr_min_1h", "pdr_std_1h", "pdr_change_1h"]
OTHER_FEATURES = ["rssi_mean", "rssi_std", "rssi_change", "rssi_vs_last_24h",
                  "cca_mean", "cca_retries_mean", "cca_failed", "cca_high",
                  "hour_sin", "hour_cos"]
FEATURE_SETS = {"pdr only": PDR_FEATURES, "all features": PDR_FEATURES + OTHER_FEATURES}


def candidates():
    """The settings to try for each model. Validation decides which one is used."""
    return {
        "logistic regression": [
            LogisticRegression(alpha=a, max_iter=2000) for a in (100, 10, 1)],
        "random forest": [
            RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, n_jobs=2,
                                   random_state=SEED) for leaf in (20, 50, 100)],
        "gradient boosting": [
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=trees,
                                           max_leaf_nodes=leaves, early_stopping=False,
                                           random_state=SEED)
            for trees in (100, 300) for leaves in (8, 16, 31)],
    }


def build(model, features):
    """Put the preparation steps and the model together, so they are always used together."""
    # The medians and scales are learned from the training rows only.
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    prepare = ColumnTransformer([("numbers", numbers, features),
                                 ("modulation", OneHotEncoder(), ["modulation"])])
    return make_pipeline(prepare, model)


def risk(model, rows):
    """The model's estimate, from 0 to 1, that each row will degrade."""
    # The forest adds its trees in a varying order, which changes the 16th decimal. Rounding
    # keeps a row that sits exactly on the warning limit from flipping between runs.
    return pd.Series(model.predict_proba(rows)[:, 1].round(9), index=rows.index)


def limit_for_false_alarms(risks, label, allowed_rate):
    """Lowest risk limit that keeps false alarms at or below the allowed rate."""
    good_rows = np.sort(risks[label == 0])[::-1]            # highest risk first
    return good_rows[int(allowed_rate * len(good_rows))]    # warn only above this value


def model_file(model_name, feature_name):
    return MODELS / f"{model_name}_{feature_name}.joblib".replace(" ", "_")


def try_option(option, features, train, validation):
    """Train one option. Average precision tells how well it ranks the validation rows."""
    model = build(option, features).fit(train, train["label"])
    return model, average_precision_score(validation["label"], risk(model, validation))


def train_all(train, validation):
    """Train every option, keep the best one per model and feature set, and save it."""
    # Every model gets the same false alarm rate as the best baseline, so recall can be compared.
    pdr_limit, _ = choose_limit(validation)
    allowed_rate = score(validation, current_pdr(validation, pdr_limit))["false_alarm_rate"]

    jobs = [(feature_name, model_name, option) for feature_name in FEATURE_SETS
            for model_name, options in candidates().items() for option in options]
    trained = joblib.Parallel(n_jobs=4)(        # four options at a time
        joblib.delayed(try_option)(option, FEATURE_SETS[feature_name], train, validation)
        for feature_name, _, option in jobs)

    best = {}
    for (feature_name, model_name, option), (model, ap) in zip(jobs, trained):
        print(f"{feature_name:13} {ap:.4f}  {' '.join(str(option).split())}")
        key = (model_name, feature_name)
        if key not in best or ap > best[key][1]:
            best[key] = (model, ap)

    MODELS.mkdir(exist_ok=True)
    for key, (model, _) in best.items():
        limit = limit_for_false_alarms(risk(model, validation), validation["label"], allowed_rate)
        joblib.dump({"model": model, "limit": limit}, model_file(*key), compress=3)


def score_all(rows):
    """Score every saved model on all rows, and again without the short shared events."""
    results = []
    for feature_name in FEATURE_SETS:
        for model_name in candidates():
            file = model_file(model_name, feature_name)
            saved = joblib.load(file)
            start = time.perf_counter()
            risks = risk(saved["model"], rows)
            microseconds = (time.perf_counter() - start) / len(rows) * 1e6
            for rows_name, keep in [("all rows", rows["label"].notna()),
                                    ("without short events", rows["near_short_event"] == 0)]:
                results.append({
                    "rows": rows_name, "model": model_name, "features": feature_name,
                    "average_precision": average_precision_score(rows["label"][keep], risks[keep]),
                    **score(rows[keep], risks[keep] > saved["limit"]),
                    "risk_limit": saved["limit"],
                    "size_kb": file.stat().st_size / 1024,
                    "microseconds_per_row": microseconds,
                })
    return pd.DataFrame(results).sort_values("rows", kind="stable")


def main():
    rows = load_windows()
    if "--test" in sys.argv:
        name, part = "test", rows[rows["split"] == "test"]
    else:
        name, part = "validation", rows[rows["split"] == "val"]
        train_all(rows[rows["split"] == "train"], part)

    results = score_all(part)
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / f"models_{name}.csv", index=False)
    print(f"\nResults on {name}")
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
