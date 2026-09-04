# src/train_lightgbm.py
"""
Trains the final classifier: frozen BERT embeddings + handcrafted stylistic
features (src/features.py) -> LightGBM.

Label convention matches the rest of the repo (evaluate.py etc.): 0 = real, 1 = fake.

Usage:
    python -m src.train_lightgbm
"""

import json
import os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from src.embeddings import compute_and_cache_embeddings
from src.features import FEATURE_NAMES, extract_feature_vector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed_v2")
EMBED_CACHE_DIR = os.path.join(BASE_DIR, "data", "embeddings_cache")
MODEL_DIR = os.path.join(BASE_DIR, "models", "lgbm_fake_news")

EMBED_DIM = 768
EMBED_FEATURE_NAMES = [f"bert_{i}" for i in range(EMBED_DIM)]
ALL_FEATURE_NAMES = EMBED_FEATURE_NAMES + FEATURE_NAMES


def load_split(name: str):
    df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"{name}.parquet"))
    embeddings = compute_and_cache_embeddings(
        df, os.path.join(EMBED_CACHE_DIR, f"{name}.npz")
    )
    print(f"Extracting handcrafted features for {name} ({len(df)} docs)...")
    handcrafted = np.vstack(
        [
            extract_feature_vector(row.text, row.title)
            for row in df.itertuples(index=False)
        ]
    )
    X = np.hstack([embeddings, handcrafted]).astype(np.float32)
    y = (df["label"].values == "fake").astype(int)
    return X, y


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading train split...")
    X_train, y_train = load_split("train")
    print("Loading val split...")
    X_val, y_val = load_split("val")
    print("Loading test split...")
    X_test, y_test = load_split("test")

    print(f"\nShapes: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    print(f"Train label balance: real={np.sum(y_train==0)}, fake={np.sum(y_train==1)}")

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=63,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        is_unbalance=True,
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining LightGBM (with early stopping on val AUC)...")
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)],
    )

    print(f"\nBest iteration: {clf.best_iteration_}")

    # --------------------
    # Evaluation on held-out test set
    # --------------------
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, target_names=["real", "fake"])
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Test ROC-AUC:  {auc:.4f}")
    print("\nClassification report:\n", report)
    print("Confusion matrix (rows=true, cols=pred, order=[real, fake]):\n", cm)

    # --------------------
    # Feature importance sanity check
    # --------------------
    importances = pd.Series(clf.feature_importances_, index=ALL_FEATURE_NAMES)
    importances = importances.sort_values(ascending=False)
    top_share = importances.iloc[0] / importances.sum() if importances.sum() > 0 else 0
    print(f"\nTop feature share of total importance: {top_share:.3%}")
    print("\nTop 20 features by importance:")
    print(importances.head(20).to_string())

    n_handcrafted_in_top20 = sum(1 for name in importances.head(20).index if name in FEATURE_NAMES)
    print(f"\nHandcrafted (non-embedding) features in top 20: {n_handcrafted_in_top20}/20")

    # --------------------
    # Save model + manifest
    # --------------------
    model_path = os.path.join(MODEL_DIR, "model.joblib")
    joblib.dump(clf, model_path)

    manifest = {
        "feature_names": ALL_FEATURE_NAMES,
        "embed_dim": EMBED_DIM,
        "bert_model": "bert-base-uncased",
        "label_map": {"0": "real", "1": "fake"},
        "test_accuracy": acc,
        "test_roc_auc": auc,
    }
    with open(os.path.join(MODEL_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved model to {model_path}")
    print(f"Saved manifest to {os.path.join(MODEL_DIR, 'manifest.json')}")


if __name__ == "__main__":
    main()
