import pandas as pd

from src.audit_leakage import audit


def test_flags_near_perfect_separator():
    rows = []
    for i in range(60):
        rows.append({"text": f"washington reuters official said today about topic {i}", "label": "real"})
    for i in range(60):
        rows.append({"text": f"you wont believe this shocking story number {i}", "label": "fake"})
    df = pd.DataFrame(rows)

    _, near_perfect = audit(df, min_df=1)

    assert "reuters" in near_perfect["token"].values


def test_no_false_positive_on_shared_vocab():
    # Same word pool in both classes, shuffled per row, so no single token
    # can perfectly separate real from fake -- only genuine chi2 ranking varies.
    import random

    random.seed(0)
    pool = ["market", "committee", "report", "meeting", "policy", "official", "statement", "budget"]
    rows = []
    for i in range(80):
        words = random.sample(pool, k=5)
        rows.append({"text": " ".join(words) + f" {i}", "label": "real" if i % 2 == 0 else "fake"})
    df = pd.DataFrame(rows)

    _, near_perfect = audit(df, min_df=1)

    assert near_perfect.empty
