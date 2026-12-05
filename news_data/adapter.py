"""Adapt the HF financial-news-multisource dataset to noisy_unscored.

This module is the only place that knows the HF dataset's native schema
(date, text, extra_fields, dataset). Everything downstream of
data/raw/news_raw/ uses config.SCHEMAS["noisy_unscored"] only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from market_data import config, io


def adapt_hf_shard(shard: pd.DataFrame, source: str = "hf_multisource") -> pd.DataFrame:
    """Map one HF parquet shard to noisy_unscored rows.

    One HF row with extra_fields.stocks=["AAPL","MSFT"] becomes two output
    rows — one per ticker, matching noisy_unscored's (article_id, ticker)
    uniqueness.

    article_id = sha256(url | published_at.isoformat()) so the same
    article arriving via a later shard yields the same id (idempotent).

    published_at is normalized to UTC-naive per config convention. If the
    HF date is already tz-naive, it is treated as UTC.
    """
    rows = []
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    for _, r in shard.iterrows():
        extra = json.loads(r["extra_fields"]) if r["extra_fields"] else {}
        stocks = extra.get("stocks") or []
        if not stocks:
            continue
        url = extra.get("url") or ""
        pub = pd.Timestamp(r["date"])
        if pub.tz is None:
            pub = pub.tz_localize("UTC")
        pub = pub.tz_convert("UTC").tz_localize(None)

        aid = hashlib.sha256(
            f"{url}|{pub.isoformat()}".encode()
        ).hexdigest()

        text = r["text"] or ""
        headline = text.split("\n\n", 1)[0][:512]

        for t in stocks:
            rows.append({
                "article_id":   aid,
                "published_at": pub,
                "ticker":       t,
                "source_type":  "news",
                "source":       source,
                "headline":     headline,
                "raw_text":     text,
                "url":          url,
                "scrape_date":  now,
            })
    return pd.DataFrame(rows, columns=list(config.SCHEMAS["noisy_unscored"]))


def write_adapted(shard_path: Path, out_path: Path | None = None) -> Path:
    """Read one HF parquet, adapt, write to data/raw/news_raw/.

    Default out_path is data/raw/news_raw/<shard_stem>.parquet. Each call
    writes one file — the delivery-date convention that io expects.
    """
    df = pd.read_parquet(shard_path)
    adapted = adapt_hf_shard(df)
    out_path = out_path or (config.RAW_NEWS_RAW / f"{shard_path.stem}.parquet")
    io.write_table(adapted, "noisy_unscored", path=out_path, force=True)
    return out_path