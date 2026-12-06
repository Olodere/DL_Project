"""Score noisy_unscored headlines with VADER to produce cleaned_scored.

One scoring pass per call. Multiple calls on the same input are legal
— cleaned_scored's unique key includes score_date, and the panel
builder (market_data.build.build_panel) resolves the latest pass via
ingest.load_news_for_panel.

VADER lexicon is auto-downloaded on first use; subsequent calls are
in-memory.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from market_data import config, io


def score_with_vader(
    raw: pd.DataFrame,
    *,
    score_date: pd.Timestamp | None = None,
    version: str = "vader-v1",
) -> pd.DataFrame:
    """Score headline text, return a cleaned_scored frame.

    Empty input returns an empty frame with the cleaned_scored schema.
    Scores are compound polarity in [-1, 1]; VADER guarantees this by
    construction, but we clamp to the range anyway as a tripwire.
    """
    if raw.empty:
        return pd.DataFrame(columns=list(config.SCHEMAS["cleaned_scored"]))

    sia = _get_vader()
    scores = raw["headline"].fillna("").map(
        lambda h: float(sia.polarity_scores(str(h))["compound"])
    ).clip(-1.0, 1.0)

    score_date = score_date or pd.Timestamp.now(tz="UTC").tz_localize(None)
    return pd.DataFrame({
        "article_id":              raw["article_id"].values,
        "ticker":                  raw["ticker"].values,
        "sentiment_score":         scores.values,
        "sentiment_model_version": [version] * len(raw),
        "score_date":              [score_date] * len(raw),
    })


def write_scores(
    scores: pd.DataFrame,
    *,
    out_dir: Path | None = None,
    filename: str | None = None,
) -> Path | None:
    """Write one scoring pass; do not overwrite existing passes.

    Default filename includes microseconds so two calls within the same
    second produce distinct files (cleaned_scored is immutable;
    force=False means a filename collision raises — which is correct,
    it means we tried to overwrite a prior pass).
    """
    if scores.empty:
        return None

    out_dir = Path(out_dir) if out_dir else config.RAW_NEWS_SCORED
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = filename or (
        pd.Timestamp.now().strftime("%Y%m%dT%H%M%S_%f") + ".parquet"
    )
    out_path = out_dir / filename
    io.write_table(scores, "cleaned_scored", path=out_path, force=False)
    return out_path


_VADER = None


def _get_vader():
    """Lazily construct a singleton SentimentIntensityAnalyzer.

    Downloads the VADER lexicon on first use if missing. Subsequent
    calls return the cached analyzer (construction is ~200ms).
    """
    global _VADER
    if _VADER is not None:
        return _VADER
    from nltk.sentiment import SentimentIntensityAnalyzer
    try:
        _VADER = SentimentIntensityAnalyzer()
    except LookupError:
        import nltk
        nltk.download("vader_lexicon", quiet=True)
        _VADER = SentimentIntensityAnalyzer()
    return _VADER