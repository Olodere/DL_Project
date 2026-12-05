"""Score noisy_unscored headlines with VADER to produce cleaned_scored."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

from market_data import config, io, ingest


def score_with_vader(
    raw: pd.DataFrame,
    *,
    score_date: pd.Timestamp | None = None,
    version: str = "vader-v1",
) -> pd.DataFrame:
    """Score headlines, return a cleaned_scored frame.

    One scoring pass per call. Multiple calls on the same input are legal
    — cleaned_scored's unique key includes score_date.
    """
    if raw.empty:
        return pd.DataFrame(columns=list(config.SCHEMAS["cleaned_scored"]))
    sia = SentimentIntensityAnalyzer()
    scores = raw["headline"].fillna("").map(
        lambda h: sia.polarity_scores(h)["compound"]
    )
    score_date = score_date or pd.Timestamp.now(tz="UTC").tz_localize(None)
    return pd.DataFrame({
        "article_id":              raw["article_id"].values,
        "ticker":                  raw["ticker"].values,
        "sentiment_score":         scores.astype("float64").values,
        "sentiment_model_version": [version] * len(raw),
        "score_date":              [score_date] * len(raw),
    })


def write_scores(scores: pd.DataFrame, out_path: Path | None = None) -> Path:
    out_path = out_path or (
        config.RAW_NEWS_SCORED
        / f"{pd.Timestamp.now().strftime('%Y%m%dT%H%M%S')}.parquet"
    )
    io.write_table(scores, "cleaned_scored", path=out_path, force=False)
    return out_path