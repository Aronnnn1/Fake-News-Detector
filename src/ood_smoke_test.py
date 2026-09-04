# src/ood_smoke_test.py
"""
Out-of-distribution sanity check: run the trained model against freshly
scraped articles it has never seen from sources outside the ISOT training
corpus (BBC, AP, NPR, The Guardian, Al Jazeera) plus known satire (The
Onion). This is the check that actually answers "does this generalize",
since held-out test-set metrics alone can't detect a still-leaky model
(the whole reason this rebuild happened).

`expected` is a rough eyeball label, not ground truth: mainstream wire/desk
journalism -> "real", satire -> not genuine reporting, so a "fake"-leaning
or at least non-confident "real" call is reasonable -- treat mismatches as
prompts to inspect the article, not automatic failures.

Usage:
    python -m src.ood_smoke_test
"""

from src.predict import predict_from_url

URLS = [
    # Mainstream outlets not in the ISOT training corpus
    ("https://www.bbc.com/news/articles/c1w1e2542wno", "real"),
    ("https://www.bbc.com/news/articles/c235n47g8g8o", "real"),
    ("https://www.bbc.com/news/articles/c3ek3l9gp7go", "real"),
    ("https://www.bbc.com/news/articles/c4gkxppljpyo", "real"),
    ("https://www.bbc.com/news/articles/c5ye2gyz0x4o", "real"),
    ("https://apnews.com/article/american-objects-bagels-food-jewish-fd30eb738f0a4b4b10564d1551fd58c7", "real"),
    ("https://apnews.com/article/amish-shah-arizona-democratic-house-primary-c1631e29aaeef27cdf4ea40cb352069d", "real"),
    ("https://apnews.com/article/aviation-safety-panam-flight-attendant-briefing-c581438fdefb797d831370e8b1ff6e74", "real"),
    ("https://apnews.com/article/border-wall-lawsuit-texas-immigration-deportations-45c15c882a9a85021dfee7ec34afc32d", "real"),
    ("https://www.npr.org/2026/07/22/nx-s1-5887428/2026-midterm-election-trump-campaign-rally", "real"),
    ("https://www.theguardian.com/environment/2026/jul/23/orcas-ramming-prey-hard-explodes-playing-game", "real"),
    ("https://www.theguardian.com/film/2026/jul/23/benedict-cumberbatch-20-best-films-ranked", "real"),
    ("https://www.aljazeera.com/news/2026/7/22/iranian-missiles-show-deadly-precision-amid-us-iran-war-escalation", "real"),
    ("https://www.aljazeera.com/news/2026/7/23/indian-activist-wangchuk-ends-26-day-hunger-strike-over-exam-paper-leaks", "real"),
    ("https://www.aljazeera.com/news/2026/7/23/iraqi-pm-makes-first-official-visit-to-iran-to-deepen-ties", "real"),
    # Known satire (not real reporting; strong style contrast to wire journalism)
    ("https://theonion.com/chippendales-recalls-4000-tons-of-tainted-man-meat/", "fake"),
    ("https://theonion.com/jd-usha-vance-welcome-baby-boy/", "fake"),
    ("https://theonion.com/new-geneva-convention-allows-use-of-child-soldiers-with-signed-permission-slip/", "fake"),
    ("https://theonion.com/law-roach-asks-store-associate-if-she-has-tom-holland-in-different-size/", "fake"),
    ("https://theonion.com/overbearing-girlfriend-expects-man-to-take-feelings-in-head-use-words-to-say-them-into-world/", "fake"),
]


def main():
    correct = 0
    total = 0
    for url, expected in URLS:
        result = predict_from_url(url)
        if "error" in result:
            print(f"[SKIP] {url} -> {result['error']}")
            continue
        total += 1
        match = "OK" if result["label"] == expected else "??"
        if result["label"] == expected:
            correct += 1
        print(
            f"[{match}] expected={expected:5s} got={result['label']:5s} "
            f"p={result['probability']:.3f}  {url}"
        )

    print(f"\n{correct}/{total} matched the rough expected label ({total - correct} to eyeball manually).")


if __name__ == "__main__":
    main()
