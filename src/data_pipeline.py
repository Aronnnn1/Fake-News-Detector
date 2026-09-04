# src/data_pipeline.py
"""
Build a leakage-scrubbed train/val/test split from three merged sources:

  1. ISOT (data/raw/Fake.csv, True.csv)          -- Reuters wire vs. a set of
                                                     tabloid/blog sites.
  2. WELFake (data/external/welfake.csv)          -- a merge of 4 other
                                                     datasets (Kaggle, McIntire,
                                                     Reuters, BuzzFeed Political),
                                                     labels 0=real/1=fake, same
                                                     convention as ISOT.
  3. LIAR (data/external/liar/*.tsv)              -- short PolitiFact-checked
                                                     political statements from
                                                     many different speakers,
                                                     collapsed to binary (drops
                                                     the ambiguous half-true/
                                                     barely-true middle labels).

Mixing sources beyond ISOT's single Reuters-vs-tabloid pair is the point: a
model trained on only two sources can hit high accuracy just by learning
"which outlet does this sound like" rather than anything about misinformation
itself (see README). More, independent real/fake source pairs make that
shortcut harder to take.

Fixes verified near-perfect leaks in the raw data (see project notes):
  1. Wire-service dateline ("WASHINGTON (Reuters) - ...") -- present in both
     ISOT's and WELFake's real articles (WELFake also merges in Reuters
     content), stripped here.
  2. ISOT's `subject`/`date` columns partition perfectly by label -> dropped
     entirely, never loaded as features.
  3. LIAR's speaker credibility-history columns (past true/false counts) would
     leak the label directly if used as features -> only the statement text
     itself is used, exactly like the other two sources.

Cleaning here is deliberately light: collapse whitespace, strip URLs/wire
boilerplate, but keep case and punctuation intact. Downstream, BERT's
tokenizer and the handcrafted stylistic features in features.py both need
the raw surface form -- stopword/case/punctuation stripping was the old
pipeline's mistake.

Deduplication uses a normalized-prefix hash (not a full-text hash) so that
the same underlying article appearing in both ISOT and WELFake (WELFake
includes Reuters content too) still collapses to one row even if the two
copies were truncated or whitespace-normalized slightly differently.
"""

import os
import re
import csv
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
EXTERNAL_DIR = os.path.join(BASE_DIR, "data", "external")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed_v2")

FAKE_CSV = os.path.join(RAW_DIR, "Fake.csv")
TRUE_CSV = os.path.join(RAW_DIR, "True.csv")
WELFAKE_CSV = os.path.join(EXTERNAL_DIR, "welfake.csv")
LIAR_DIR = os.path.join(EXTERNAL_DIR, "liar")

# LIAR's 6-way labels collapsed to binary; half-true/barely-true are dropped
# as too ambiguous to assign confidently either way.
LIAR_REAL_LABELS = {"true", "mostly-true"}
LIAR_FAKE_LABELS = {"false", "pants-fire"}
LIAR_COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "job_title", "state",
    "party", "barely_true_count", "false_count", "half_true_count",
    "mostly_true_count", "pants_fire_count", "context",
]

# Matches leading datelines like "WASHINGTON (Reuters) - ", "NEW YORK/WASHINGTON (Reuters) - ",
# or a bare "(Reuters) - " with no location, for the wire services present in this corpus.
DATELINE_RE = re.compile(
    r"^\(?([A-Z][A-Za-z.,'’]*(?:[\s/][A-Z][A-Za-z.,'’]*)*)?\s*\((Reuters|AP|AFP)\)\s*[-—]\s*"
)

# Matches trailing wire-service bylines, e.g. "(Reporting by X; Editing by Y)"
BYLINE_RE = re.compile(
    r"\(?\s*(Additional )?[Rr]eporting by .*$"
)

# Matches trailing photo-credit boilerplate -- "Photo by X/Getty Images.",
# "Featured image via X/Getty Images", "Featured Image: X", "Featured image
# is a screenshot..." -- a scraping-template artifact of the fake-news sites
# in both ISOT and WELFake, not article content. "Featured Image" alone is
# distinctive enough to match without requiring a specific separator word;
# "Photo" still requires by/via/credit so we don't eat sentences that merely
# mention a photo. Anchored to end-of-string with a short trailing window so
# it never eats real content deeper in the article.
PHOTO_CREDIT_RE = re.compile(
    r"(Featured [Ii]mage\b.{0,120}|Photo (by|via|[Cc]redit:?)\b.{0,120})$",
    re.IGNORECASE,
)
PHOTO_CREDIT_MAX_TAIL = 160  # only strip if match starts within this many chars of the end

URL_RE = re.compile(r"http\S+|www\.\S+|pic\.twitter\.com/\S+")
WHITESPACE_RE = re.compile(r"\s+")

DEDUP_PREFIX_LEN = 300  # chars of normalized text used for the cross-source dedup key


def strip_dateline(text: str) -> str:
    return DATELINE_RE.sub("", text, count=1)


def strip_trailing_byline(text: str) -> str:
    return BYLINE_RE.sub("", text)


def strip_trailing_photo_credit(text: str) -> str:
    match = PHOTO_CREDIT_RE.search(text)
    if match and (len(text) - match.start()) < PHOTO_CREDIT_MAX_TAIL:
        return text[: match.start()].rstrip()
    return text


def light_clean(text: str) -> str:
    """Whitespace/URL/boilerplate cleanup only -- keeps case and punctuation."""
    if not text:
        return ""
    text = text.replace("\xa0", " ")
    text = URL_RE.sub("", text)
    text = strip_dateline(text)
    text = strip_trailing_byline(text)
    text = strip_trailing_photo_credit(text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def _dedup_key(title: str, text: str) -> str:
    """Cross-source near-duplicate key: normalized prefix of title+text, not
    the full text, so the same article reprinted/truncated slightly
    differently across sources (e.g. ISOT vs. WELFake's own Reuters copies)
    still collapses to one row."""
    norm = WHITESPACE_RE.sub(" ", f"{title} {text}".lower()).strip()
    return hashlib.md5(norm[:DEDUP_PREFIX_LEN].encode("utf-8")).hexdigest()


def load_isot() -> list:
    records = []
    for path, label in [(FAKE_CSV, "fake"), (TRUE_CSV, "real")]:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_title = (row.get("title") or "").strip()
                raw_text = (row.get("text") or "").strip()
                if not raw_text:
                    continue
                title = light_clean(raw_title)
                text = light_clean(raw_text)
                if not text:
                    continue
                records.append({"title": title, "text": text, "label": label, "source": "isot"})
    return records


def load_welfake() -> list:
    if not os.path.exists(WELFAKE_CSV):
        print(f"WELFake not found at {WELFAKE_CSV}, skipping.")
        return []

    df = pd.read_csv(WELFAKE_CSV)
    records = []
    for row in df.itertuples(index=False):
        raw_text = str(row.text) if pd.notna(row.text) else ""
        if not raw_text.strip():
            continue
        raw_title = str(row.title) if pd.notna(row.title) else ""
        label = "real" if int(row.label) == 0 else "fake"
        title = light_clean(raw_title)
        text = light_clean(raw_text)
        if not text:
            continue
        records.append({"title": title, "text": text, "label": label, "source": "welfake"})
    return records


def load_liar() -> list:
    if not os.path.isdir(LIAR_DIR):
        print(f"LIAR dataset not found at {LIAR_DIR}, skipping.")
        return []

    records = []
    for fname in ("train.tsv", "valid.tsv", "test.tsv"):
        path = os.path.join(LIAR_DIR, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, sep="\t", header=None, names=LIAR_COLUMNS, quoting=csv.QUOTE_NONE)
        for row in df.itertuples(index=False):
            raw_label = str(row.label).strip().lower()
            if raw_label in LIAR_REAL_LABELS:
                label = "real"
            elif raw_label in LIAR_FAKE_LABELS:
                label = "fake"
            else:
                continue  # drop half-true / barely-true -- too ambiguous to binarize

            raw_text = str(row.statement) if pd.notna(row.statement) else ""
            text = light_clean(raw_text)
            if not text:
                continue
            # No natural "title" for a short statement -- leave empty.
            records.append({"title": "", "text": text, "label": label, "source": "liar"})
    return records


def build_dataframe() -> pd.DataFrame:
    records = []
    isot = load_isot()
    welfake = load_welfake()
    liar = load_liar()
    print(f"Loaded: isot={len(isot)}, welfake={len(welfake)}, liar={len(liar)}")

    records += isot
    records += welfake
    records += liar

    df = pd.DataFrame.from_records(records)
    before = len(df)

    df["_dedup_key"] = [
        _dedup_key(t, x) for t, x in zip(df["title"], df["text"])
    ]
    df = df.drop_duplicates(subset="_dedup_key").drop(columns="_dedup_key")
    after = len(df)
    print(f"Merged {before} rows, {before - after} exact/near-duplicates removed (incl. cross-source), {after} remain.")

    df = df.reset_index(drop=True)
    df["row_id"] = df.index
    return df


def split_and_save(df: pd.DataFrame, seed: int = 42):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Stratify on label+source combined so every split keeps both a balanced
    # label ratio AND a balanced mix of sources -- otherwise e.g. LIAR (the
    # smallest source) could end up disproportionately in one split.
    strat_key = df["label"] + "_" + df["source"]

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=strat_key
    )
    temp_strat_key = temp_df["label"] + "_" + temp_df["source"]
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_strat_key
    )

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
        split_df.to_parquet(out_path, index=False)
        label_counts = split_df["label"].value_counts().to_dict()
        source_counts = split_df["source"].value_counts().to_dict()
        print(f"{name}: {len(split_df)} rows -> {out_path}  (labels: {label_counts}, sources: {source_counts})")


def main():
    df = build_dataframe()
    print("\nOverall label counts:", df["label"].value_counts().to_dict())
    print("Overall source counts:", df["source"].value_counts().to_dict())
    print("\nLabel x source breakdown:")
    print(df.groupby(["source", "label"]).size().to_string())
    split_and_save(df)


if __name__ == "__main__":
    main()
