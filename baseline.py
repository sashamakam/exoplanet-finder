"""Reproduce the three-feature Kepler baseline without a notebook or network call."""

import argparse
import io
import json
from pathlib import Path

import joblib
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "data/kepler_dr24_tce_baseline.csv"
FEATURES = ["tce_period", "tce_duration", "tce_depth"]
ARCHIVE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
QUERY = """
SELECT kepid, tce_period, tce_duration, tce_depth, av_training_set
FROM q1_q17_dr24_tce
"""


def read_catalogue(refresh=False):
    """Use the exact snapshot by default. Refresh explicitly to query NASA TAP."""
    if refresh or not SNAPSHOT.exists():
        response = requests.get(
            ARCHIVE, params={"query": QUERY, "format": "csv"}, timeout=120
        )
        response.raise_for_status()
        table = pd.read_csv(io.StringIO(response.text))
        if table.empty or not {"kepid", "av_training_set", *FEATURES} <= set(table):
            raise ValueError("Unexpected response from the NASA Exoplanet Archive")
        SNAPSHOT.parent.mkdir(exist_ok=True)
        table.to_csv(SNAPSHOT, index=False)
        return table
    return pd.read_csv(SNAPSHOT)


def labelled_signals(table):
    known = table["av_training_set"].isin(["PC", "AFP", "NTP"])
    data = table.loc[known].dropna(subset=["kepid", *FEATURES]).copy()
    data["planet"] = (data["av_training_set"] == "PC").astype(int)
    return data


def split_by_star(data):
    """Reserve about 10% of stars for testing and 10% for validation."""
    def split(frame, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=42)
        first, second = next(splitter.split(frame, groups=frame["kepid"]))
        return frame.iloc[first].copy(), frame.iloc[second].copy()

    development, test = split(data, 0.1)
    train, validation = split(development, 1 / 9)
    return train, validation, test


def fit_baseline(train):
    model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.1, early_stopping=False, random_state=42
    )
    return model.fit(train[FEATURES], train["planet"])


def evaluate(model, validation):
    y = validation["planet"]
    scores = model.predict_proba(validation[FEATURES])[:, 1]
    predictions = (scores >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Replace the local archive snapshot")
    parser.add_argument("--save-model", action="store_true", help="Save a local joblib model")
    args = parser.parse_args()
    table = read_catalogue(args.refresh)
    data = labelled_signals(table)
    train, validation, test = split_by_star(data)
    model = fit_baseline(train)
    report = {
        "catalogue_rows": len(table),
        "labelled_rows": len(data),
        "split": {
            name: {"signals": len(frame), "stars": int(frame["kepid"].nunique())}
            for name, frame in (("train", train), ("validation", validation), ("test", test))
        },
        "validation": evaluate(model, validation),
    }
    print(json.dumps(report, indent=2))
    if args.save_model:
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(model, ROOT / "models/baseline_v1.joblib")


if __name__ == "__main__":
    main()
