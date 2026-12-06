"""Adapt the HF financial-news-multisource dataset to noisy_unscored.

This module is the only place that knows the HF dataset's native schema
(date, text, extra_fields, dataset). Everything downstream uses
config.SCHEMAS["noisy_unscored"] only.

article_id is derived from (url | published_at) — or, if url is empty,
from (text[:128] | published_at). Stable across shard re-downloads, so
re-adaptation is idempotent (force=True on write).

Day-level HF rows carry a midnight-UTC date and a separate
extra_fields.anchor_policy. This adapter does NOT try to resolve that
ambiguity — it stores published_at as-is (UTC-naive) and defers
session bucketing to build_panel's prev_close_to_close logic.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from market_data import config, io


_REQUIRED_HF_COLUMNS = ("date", "text")


def adapt_hf_shard(
    shard: pd.DataFrame,
    *,
    source: str = "hf_multisource",
    scrape_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Map one HF shard to noisy_unscored rows.

    One HF row with extra_fields.stocks=["AAPL","MSFT"] becomes two
    output rows — one per ticker. Rows with no stocks list, no date,
    or neither text nor url are skipped: they cannot yield a valid
    (article_id, ticker) row.

    Empty result returns an empty DataFrame with the noisy_unscored
    columns, not an error — a shard with only invalid rows is not a
    pipeline failure.
    """
    missing = [c for c in _REQUIRED_HF_COLUMNS if c not in shard.columns]
    if missing:
        raise ValueError(f"HF shard missing columns: {missing}")

    now = scrape_date or pd.Timestamp.now(tz="UTC").tz_localize(None)
    rows: list[dict] = []

    for _, r in shard.iterrows():
        extra = _parse_extra(r.get("extra_fields"))
        stocks = extra.get("stocks") or []
        if not stocks:
            continue

        pub = r.get("date")
        if pd.isna(pub):
            continue
        pub = _to_utc_naive(pd.Timestamp(pub))

        text = r.get("text") or ""
        url = extra.get("url") or ""
        if not text and not url:
            continue

        aid_key = url if url else text[:128]
        aid = hashlib.sha256(
            f"{aid_key}|{pub.isoformat()}".encode()
        ).hexdigest()

        headline = text.split("\n\n", 1)[0][:512]

        for ticker in stocks:
            rows.append({
                "article_id":   aid,
                "published_at": pub,
                "ticker":       ticker,
                "source_type":  "news",
                "source":       source,
                "headline":     headline,
                "raw_text":     text,
                "url":          url,
                "scrape_date":  now,
            })

    if not rows:
        return pd.DataFrame(columns=list(config.SCHEMAS["noisy_unscored"]))
    return pd.DataFrame(rows, columns=list(config.SCHEMAS["noisy_unscored"]))


def write_adapted(
    shard_path: Path,
    *,
    out_dir: Path | None = None,
    scrape_date: pd.Timestamp | None = None,
) -> Path:
    """Adapt one HF parquet file and write to data/raw/news_raw/.

    Filename derived from shard stem so re-running is overwrite-in-place.
    force=True is correct: identical inputs produce identical article_ids,
    so the output is deterministic and re-running is safe.

    Empty adapted frame returns the would-be path without writing.
    """
    shard_path = Path(shard_path)
    df = pd.read_parquet(shard_path)
    adapted = adapt_hf_shard(df, scrape_date=scrape_date)

    out_dir = Path(out_dir) if out_dir else config.RAW_NEWS_RAW
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{shard_path.stem}.parquet"

    if adapted.empty:
        return out_path

    io.write_table(adapted, "noisy_unscored", path=out_path, force=True)
    return out_path


def _parse_extra(raw) -> dict:
    """extra_fields may be a JSON string (HF on-disk) or a dict (in-memory)."""
    if raw is None:
        return {}
    if isinstance(raw, float) and pd.isna(raw):
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}


def _to_utc_naive(ts: pd.Timestamp) -> pd.Timestamp:
    """HF dates are documented as UTC. Naive values are treated as UTC;
    tz-aware values are converted."""
    if ts.tz is None:
        return ts
    return ts.tz_convert("UTC").tz_localize(None)