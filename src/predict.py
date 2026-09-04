# src/predict.py
"""
Serving-time inference: frozen BERT embedding + handcrafted stylistic
features -> LightGBM. Mirrors the exact feature vector built during training
(src/train_lightgbm.py) -- same order, same functions -- so predictions are
consistent with the evaluated model.

Label convention: 0 = real, 1 = fake (matches evaluate.py / train_lightgbm.py).
"""

import os

# Must happen before torch or lightgbm are imported anywhere in this process.
# Both bundle their own OpenMP runtime (torch's built-in one vs LightGBM's
# Homebrew libomp); running real parallel work from both in the same process
# reliably segfaults or deadlocks on macOS. Since inference here is one
# document at a time, single-threaded is a fine trade for not crashing --
# the offline batch path (src/embeddings.py CLI, src/train_lightgbm.py) never
# loads LightGBM and torch together this way, so it opts back into full
# multi-threading via _use_all_cpu_threads().
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import joblib
import lightgbm  # noqa: F401  (import order guard, see above)
import numpy as np

from src.embeddings import embed_texts
from src.extract_text import extract_article_from_url
from src.features import extract_feature_vector, extract_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "lgbm_fake_news")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")

# Tuned above the naive 0.5 cutoff. With the 3-source training mix (ISOT +
# WELFake + LIAR), the model's "real" class became more heterogeneous, and
# at 0.5 it was flagging several genuine mainstream articles (BBC/AP/Guardian)
# as fake in an out-of-distribution smoke test (src/ood_smoke_test.py).
# Sweeping the threshold on that same smoke test showed 0.75 recovers real-
# article accuracy back to par while keeping most of the (large) gain in
# catching stylistically-varied fake/satirical content -- and a false "fake"
# accusation against real journalism is a worse failure mode for this tool
# than an occasional missed fake, so biasing toward real-recall is also the
# right product tradeoff, not just the data-optimal one.
FAKE_THRESHOLD = 0.75

_lgbm_model = None


def _get_lgbm():
    global _lgbm_model
    if _lgbm_model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model at {MODEL_PATH}. Run `python -m src.train_lightgbm` first."
            )
        _lgbm_model = joblib.load(MODEL_PATH)
    return _lgbm_model


def build_feature_vector(text: str, title: str = "") -> np.ndarray:
    embedding = embed_texts([text], show_progress=False)[0]
    handcrafted = extract_feature_vector(text, title)
    return np.concatenate([embedding, handcrafted]).reshape(1, -1).astype(np.float32)


def predict(text: str, title: str = ""):
    """Predict label ('real' or 'fake') and probability for a single article."""
    model = _get_lgbm()
    X = build_feature_vector(text, title)
    probs = model.predict_proba(X)[0]  # [P(real), P(fake)]
    label = "fake" if probs[1] >= FAKE_THRESHOLD else "real"
    return label, float(probs[1] if label == "fake" else probs[0])


def predict_from_url(url: str):
    """Fetch an article from a URL and predict its label."""
    result = extract_article_from_url(url)
    if not result or not result.get("text"):
        return {"error": f"Could not extract article text from {url}"}

    text = result["text"]
    title = result.get("title") or ""

    label, probability = predict(text, title)
    return {
        "label": label,
        "probability": probability,
        "title": title,
        "text": text[:500],
        # Computed on the same full (untruncated) text/title that was
        # actually fed to the model, so this matches the prediction above --
        # not the 500-char snippet returned in "text" for display.
        "features": extract_features(text, title),
        "source": result.get("source"),
        "url": url,
    }
