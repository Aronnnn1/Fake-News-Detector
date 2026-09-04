import numpy as np

from src.features import FEATURE_NAMES, extract_features, extract_feature_vector


def test_empty_text_does_not_crash():
    feats = extract_features("", "")
    assert set(feats.keys()) == set(FEATURE_NAMES)
    assert feats["word_count"] == 0.0
    assert all(np.isfinite(v) for v in feats.values())


def test_feature_names_order_matches_vector():
    feats = extract_features("Hello world! This is great.", "Hello world")
    vec = extract_feature_vector("Hello world! This is great.", "Hello world")
    assert vec.shape == (len(FEATURE_NAMES),)
    for i, name in enumerate(FEATURE_NAMES):
        assert vec[i] == np.float32(feats[name])


def test_deterministic():
    text = "BREAKING: you won't believe what happened next!!! Click here."
    v1 = extract_feature_vector(text, "Shocking News")
    v2 = extract_feature_vector(text, "Shocking News")
    assert np.array_equal(v1, v2)


def test_all_caps_and_exclamation_signal():
    shouty = "THIS IS INSANE!!! YOU WON'T BELIEVE IT!!!"
    calm = "The committee released its report on Tuesday, citing several findings."
    shouty_feats = extract_features(shouty)
    calm_feats = extract_features(calm)
    assert shouty_feats["all_caps_word_ratio"] > calm_feats["all_caps_word_ratio"]
    assert shouty_feats["exclamation_ratio"] > calm_feats["exclamation_ratio"]


def test_formal_attribution_lowers_second_person_ratio():
    formal = "The minister said on Wednesday that the policy would take effect immediately."
    informal = "You won't believe what your friends are saying about this, just watch."
    formal_feats = extract_features(formal)
    informal_feats = extract_features(informal)
    assert informal_feats["second_person_ratio"] > formal_feats["second_person_ratio"]


def test_title_body_jaccard_bounds():
    feats = extract_features("stock market crashes today amid fears", "stock market crashes")
    assert 0.0 <= feats["title_body_jaccard"] <= 1.0
    assert feats["title_body_jaccard"] > 0.0
