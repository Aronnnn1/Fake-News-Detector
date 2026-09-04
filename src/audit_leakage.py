# src/audit_leakage.py
"""
Standalone, rerunnable leakage detector.

Flags any token/bigram that appears in >90% of one class's documents and
<10% of the other's -- the signature of a dataset artifact (e.g. a wire-
service dateline) rather than genuine content signal. Run this any time
data_pipeline.py's cleaning changes or the source CSVs change; it should
report zero near-perfect separators.

Usage:
    python -m src.audit_leakage
"""

import argparse
import os

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SPLIT = os.path.join(BASE_DIR, "data", "processed_v2", "train.parquet")

HIGH_THRESH = 0.90
LOW_THRESH = 0.10


def load_train_split() -> pd.DataFrame:
    df = pd.read_parquet(TRAIN_SPLIT)
    return df[["text", "label"]]


def audit(df: pd.DataFrame, top_n: int = 25, min_df: int = 5):
    labels = df["label"].values
    y = (labels == "fake").astype(int)

    vectorizer = CountVectorizer(
        ngram_range=(1, 2), min_df=min_df, binary=True, lowercase=True
    )
    X = vectorizer.fit_transform(df["text"].values)
    vocab = vectorizer.get_feature_names_out()

    n_real = (y == 0).sum()
    n_fake = (y == 1).sum()

    # presence rate per class for every token
    real_mask = (y == 0)
    fake_mask = (y == 1)
    real_rate = X[real_mask].sum(axis=0).A1 / max(n_real, 1)
    fake_rate = X[fake_mask].sum(axis=0).A1 / max(n_fake, 1)

    chi2_scores, _ = chi2(X, y)

    report = pd.DataFrame(
        {
            "token": vocab,
            "real_rate": real_rate,
            "fake_rate": fake_rate,
            "chi2": chi2_scores,
        }
    ).sort_values("chi2", ascending=False)

    near_perfect = report[
        ((report["real_rate"] > HIGH_THRESH) & (report["fake_rate"] < LOW_THRESH))
        | ((report["fake_rate"] > HIGH_THRESH) & (report["real_rate"] < LOW_THRESH))
    ]

    print(f"Docs: {len(df)}  (real={n_real}, fake={n_fake})")
    print(f"\nTop {top_n} tokens by chi2 (most class-discriminative):")
    print(report.head(top_n).to_string(index=False))

    print(f"\nNear-perfect separators (>{HIGH_THRESH:.0%} one class, <{LOW_THRESH:.0%} other):")
    if near_perfect.empty:
        print("  none found -- clean.")
    else:
        print(near_perfect.to_string(index=False))

    return report, near_perfect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=25)
    args = parser.parse_args()

    df = load_train_split()
    audit(df, top_n=args.top_n)


if __name__ == "__main__":
    main()
