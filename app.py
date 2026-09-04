# app.py
"""
Browser-facing UI (Flask), separate from the JSON API in src/server.py
(FastAPI). Both sit on top of the same src.predict pipeline -- this is just
the human-facing wrapper for the templates/ + static/ front end.

Run with: python app.py  (or `flask --app app run --debug`)
"""

from flask import Flask, render_template, request

from src.predict import predict_from_url

app = Flask(__name__)


def _build_analysis_bullets(feats: dict) -> list:
    """Turn this article's actual handcrafted feature values (src/features.py)
    into plain-English bullets. These are the same signals LightGBM was
    trained on -- avg_sentence_length and quote_ratio in particular are
    consistently among the top non-embedding features by importance."""
    bullets = []

    sent_len = feats.get("avg_sentence_length", 0)
    if sent_len >= 20:
        bullets.append(f"Long, formal sentences (avg {sent_len:.0f} words/sentence) — typical of wire-style reporting.")
    elif sent_len <= 10:
        bullets.append(f"Short, punchy sentences (avg {sent_len:.0f} words/sentence) — more typical of casual or clickbait writing.")
    else:
        bullets.append(f"Moderate sentence length (avg {sent_len:.0f} words/sentence).")

    second_person = feats.get("second_person_ratio", 0)
    if second_person > 0.005:
        bullets.append(f"Speaks directly to the reader (\"you/your\" appears in {second_person*100:.1f}% of words) — a conversational, blog-like tone rather than third-person reporting.")
    else:
        bullets.append("Written in third-person, formal reporting style with little direct \"you\" address.")

    # Thresholds are deliberately generous -- a single acronym (e.g. "AI", "US")
    # in a short article can otherwise push all_caps_word_ratio up on its own.
    # Below ~20 words the ratio is too noisy to say anything meaningful either way.
    word_count = feats.get("word_count", 0)
    if word_count >= 20:
        shouty = feats.get("all_caps_word_ratio", 0) > 0.08 or feats.get("exclamation_ratio", 0) > 0.005
        bullets.append(
            "Frequent ALL-CAPS words and/or exclamation marks — an attention-grabbing, sensational tone."
            if shouty else
            "No shouting (ALL-CAPS) or exclamation marks — a calmer, more measured tone."
        )

    quote_ratio = feats.get("quote_ratio", 0)
    if quote_ratio > 0.01:
        bullets.append("Leans heavily on direct quotes from named sources.")

    compound = feats.get("vader_compound", 0)
    if compound > 0.3:
        bullets.append(f"Overall positive emotional tone (sentiment score {compound:+.2f}).")
    elif compound < -0.3:
        bullets.append(f"Overall negative or charged emotional tone (sentiment score {compound:+.2f}).")
    else:
        bullets.append(f"Fairly neutral emotional tone (sentiment score {compound:+.2f}).")

    fre = feats.get("flesch_reading_ease", 0)
    if fre >= 60:
        bullets.append(f"Easy to read (Flesch reading-ease score {fre:.0f}).")
    elif fre >= 30:
        bullets.append(f"Moderately complex writing (Flesch reading-ease score {fre:.0f}).")
    else:
        bullets.append(f"Dense, technical writing (Flesch reading-ease score {fre:.0f}).")

    return bullets


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/how")
def how():
    return render_template("how.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    url = (request.form.get("news_url") or "").strip()
    if not url:
        return render_template("index.html", error="Please enter a URL to analyze."), 400

    result = predict_from_url(url)
    if "error" in result:
        return render_template("index.html", error=result["error"], news_url=url), 502

    label = "Fake News" if result["label"] == "fake" else "Real News"
    confidence = round(result["probability"] * 100, 1)
    analysis = _build_analysis_bullets(result.get("features", {}))

    return render_template(
        "result.html",
        url=url,
        label=label,
        confidence=confidence,
        extracted_text=result.get("text", ""),
        analysis=analysis,
    )


if __name__ == "__main__":
    app.run(debug=True)
