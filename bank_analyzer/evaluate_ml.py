from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from evaluate_classifier import load_labelled, make_classifier, strip_rules_matching
from modules.text_utils import DEFAULT_NORMALIZER

ml_text = DEFAULT_NORMALIZER.ml_text

MIN_PROB = 0.25
MIN_MARGIN = 0.20


def merchant_folds(df: pd.DataFrame, folds: int) -> np.ndarray:
    groups = (
        df["description"].map(ml_text).str.replace(r"\d+", "", regex=True)
        .str.split().str[:4].str.join(" ")
    )
    uniq = groups.unique()
    rng = np.random.default_rng(42)
    mapping = dict(zip(uniq, rng.integers(0, folds, len(uniq))))
    return groups.map(mapping).to_numpy()


def run(df: pd.DataFrame, folds: int, unseen: bool) -> pd.DataFrame:
    fold_id = merchant_folds(df, folds)
    parts = []
    for k in range(folds):
        train, test = df[fold_id != k], df[fold_id == k]
        if test.empty:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            clf = make_classifier(Path(tmp), MIN_PROB, MIN_MARGIN)
            if unseen:
                strip_rules_matching(clf, test["description"])
            model = clf.model
            # Training = seed rows from the rules + true labels of the other folds.
            model.add_examples(
                zip(train["description"], train["true_category"]),
                source="manual", persist=False,
            )
            model.fit()
            probs = model.predict_proba(test["description"].tolist())
            classes = np.array(model.classes)

        order = np.argsort(probs, axis=1)[:, ::-1]
        rows = np.arange(len(probs))
        best = probs[rows, order[:, 0]]
        second = probs[rows, order[:, 1]] if probs.shape[1] > 1 else np.zeros(len(probs))
        parts.append(pd.DataFrame({
            "description": test["description"].values,
            "true": test["true_category"].values,
            "pred": classes[order[:, 0]],
            "best": best,
            "second": second,
        }))

    res = pd.concat(parts, ignore_index=True)
    res["accepted"] = (res["best"] >= MIN_PROB) & (res["best"] - res["second"] >= MIN_MARGIN)
    return res


def report(res: pd.DataFrame, title: str) -> None:
    acc = accuracy_score(res["true"], res["pred"])
    f1 = f1_score(res["true"], res["pred"], average="macro", zero_division=0)
    kept = res[res["accepted"]]
    precision = (kept["true"] == kept["pred"]).mean() if len(kept) else float("nan")

    print(f"\n=== {title} ===")
    print(f"rows: {len(res)}")
    print(f"Model always answers (no thresholds): accuracy {acc:.1%}, macro F1 {f1:.3f}")
    print(f"With thresholds {MIN_PROB}/{MIN_MARGIN}: "
          f"coverage {res['accepted'].mean():.1%} (rows the model answered), "
          f"precision {precision:.1%} (of those, correct)")
    print("\nPer category (no thresholds):")
    print(classification_report(res["true"], res["pred"], zero_division=0))

    wrong = res[res["true"] != res["pred"]]
    if not wrong.empty:
        print("Most common confusions (true -> predicted):")
        print(wrong.groupby(["true", "pred"]).size()
              .sort_values(ascending=False).head(10).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labelled_file")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = load_labelled(Path(args.labelled_file)).rename(columns={"category": "true_category"})
    df["true_category"] = df["true_category"].fillna("").astype(str).str.strip()
    df = df[(df["true_category"] != "") & (df["true_category"].str.lower() != "nan")]
    df = df[df["description"].notna()].reset_index(drop=True)
    df["description"] = df["description"].astype(str)
    print(f"Loaded {len(df)} labelled rows, {df['true_category'].nunique()} categories.")

    report(run(df, args.folds, unseen=False), "ML only, rules kept in seed data (optimistic)")
    report(run(df, args.folds, unseen=True), "ML only, unseen merchants (honest)")


if __name__ == "__main__":
    main()
