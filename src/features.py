# src/features.py
"""
Handcrafted stylistic features computed directly from raw article text/title.

Deliberately uses only the article's own text -- no subject/date/source
metadata -- since those fields were found to leak label information (see
data_pipeline.py docstring). Pure functions, safe to call on a single
document at inference time or vectorized over a full training split; the
same FEATURE_NAMES order is used both places so training and serving always
build identical vectors.
"""

import re

import numpy as np
import textstat
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_vader = SentimentIntensityAnalyzer()

WORD_RE = re.compile(r"[A-Za-z']+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

FIRST_PERSON = {"i", "we", "me", "us", "my", "mine", "our", "ours"}
SECOND_PERSON = {"you", "your", "yours"}

FEATURE_NAMES = [
    "word_count",
    "char_count",
    "avg_word_length",
    "avg_sentence_length",
    "exclamation_ratio",
    "question_ratio",
    "all_caps_word_ratio",
    "digit_ratio",
    "stopword_ratio",
    "type_token_ratio",
    "quote_ratio",
    "first_person_ratio",
    "second_person_ratio",
    "title_body_jaccard",
    "vader_compound",
    "vader_pos",
    "vader_neg",
    "vader_neu",
    "flesch_reading_ease",
]


def _sentences(text: str):
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return parts or ([text] if text.strip() else [])


def _words(text: str):
    return WORD_RE.findall(text)


def _safe_div(a, b):
    return a / b if b else 0.0


def extract_features(text: str, title: str = "") -> dict:
    text = text or ""
    title = title or ""

    words = _words(text)
    n_words = len(words)
    n_chars = len(text)
    sentences = _sentences(text)
    lower_words = [w.lower() for w in words]

    if n_words == 0 or n_chars == 0:
        feats = {name: 0.0 for name in FEATURE_NAMES}
        feats["word_count"] = 0.0
        feats["char_count"] = 0.0
        return feats

    stopword_count = sum(1 for w in lower_words if w in ENGLISH_STOP_WORDS)
    all_caps_count = sum(1 for w in words if len(w) > 1 and w.isupper())
    digit_count = sum(1 for c in text if c.isdigit())
    quote_count = sum(1 for c in text if c in "\"'“”‘’")
    exclam_count = text.count("!")
    question_count = text.count("?")
    unique_words = len(set(lower_words))
    first_person_count = sum(1 for w in lower_words if w in FIRST_PERSON)
    second_person_count = sum(1 for w in lower_words if w in SECOND_PERSON)

    title_words = set(w.lower() for w in _words(title))
    body_words = set(lower_words)
    if title_words or body_words:
        union = title_words | body_words
        title_body_jaccard = _safe_div(len(title_words & body_words), len(union))
    else:
        title_body_jaccard = 0.0

    vader_scores = _vader.polarity_scores(text)

    try:
        flesch = textstat.flesch_reading_ease(text)
    except Exception:
        flesch = 0.0

    return {
        "word_count": float(n_words),
        "char_count": float(n_chars),
        "avg_word_length": _safe_div(sum(len(w) for w in words), n_words),
        "avg_sentence_length": _safe_div(n_words, len(sentences)),
        "exclamation_ratio": _safe_div(exclam_count, n_chars),
        "question_ratio": _safe_div(question_count, n_chars),
        "all_caps_word_ratio": _safe_div(all_caps_count, n_words),
        "digit_ratio": _safe_div(digit_count, n_chars),
        "stopword_ratio": _safe_div(stopword_count, n_words),
        "type_token_ratio": _safe_div(unique_words, n_words),
        "quote_ratio": _safe_div(quote_count, n_chars),
        "first_person_ratio": _safe_div(first_person_count, n_words),
        "second_person_ratio": _safe_div(second_person_count, n_words),
        "title_body_jaccard": title_body_jaccard,
        "vader_compound": float(vader_scores["compound"]),
        "vader_pos": float(vader_scores["pos"]),
        "vader_neg": float(vader_scores["neg"]),
        "vader_neu": float(vader_scores["neu"]),
        "flesch_reading_ease": float(flesch),
    }


def features_to_vector(feats: dict) -> np.ndarray:
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32)


def extract_feature_vector(text: str, title: str = "") -> np.ndarray:
    return features_to_vector(extract_features(text, title))
