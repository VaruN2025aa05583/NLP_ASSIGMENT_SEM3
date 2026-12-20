"""
Step 1: Data Loading & Preprocessing for Mobile App Reviews
Handles missing values, duplicates, URLs, unnecessary characters, and common spelling variations.
"""
import re
import pandas as pd

# Common mobile-review spelling normalization dictionary
SPELLING_MAP = {
    r"\bgud\b": "good",
    r"\bperformnce\b": "performance",
    r"\bcrashs\b": "crashes",
    r"\buplod\b": "upload",
    r"\bpics\b": "photos",
    r"\baweosme\b": "awesome",
    r"\bsooo+\b": "so",
    r"\bpls\b": "please",
    r"\basap\b": "as soon as possible",
    r"\bapp\b": "app",
    r"\bui\b": "UI",
}

def clean_text(text: str) -> str:
    """Remove URLs, special clutter, normalize whitespace and common typos."""
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Remove HTML tags if any
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalize spelling variations (case-insensitive)
    for pattern, replacement in SPELLING_MAP.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    # Keep letters, numbers, basic punctuation useful for sentiment (! ? . , ' -)
    text = re.sub(r"[^a-zA-Z0-9\s.,!?\'\-]", " ", text)
    # Collapse repeated punctuation (e.g., "!!!!" -> "!")
    text = re.sub(r"([!?.]){2,}", r"\1", text)
    # Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_and_preprocess(csv_path: str) -> tuple[pd.DataFrame, dict]:
    """Load raw CSV, preprocess reviews, and return cleaned DataFrame + summary stats."""
    df_raw = pd.read_csv(csv_path)
    stats = {
        "raw_count": len(df_raw),
        "missing_text_dropped": 0,
        "duplicates_dropped": 0,
        "missing_ratings": int(df_raw["rating"].isna().sum()) if "rating" in df_raw.columns else 0,
    }

    # Drop rows with missing/empty review_text
    df = df_raw.copy()
    df["review_text"] = df["review_text"].fillna("").astype(str)
    non_empty_mask = df["review_text"].str.strip().str.len() > 0
    stats["missing_text_dropped"] = int((~non_empty_mask).sum())
    df = df[non_empty_mask].copy()

    # Clean text
    df["clean_text"] = df["review_text"].apply(clean_text)

    # Deduplicate on normalized lowercase text
    df["_dedup_key"] = df["clean_text"].str.lower()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"])
    stats["duplicates_dropped"] = before_dedup - len(df)

    # Ensure rating is numeric (NaN allowed where unavailable)
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    df = df.reset_index(drop=True)
    stats["clean_count"] = len(df)
    return df, stats
