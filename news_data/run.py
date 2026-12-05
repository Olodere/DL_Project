"""One-command news pipeline: adapt HF shards → score → write to data/raw/."""
from __future__ import annotations

from pathlib import Path

from market_data import config, ingest
from . import adapter, score


def run_pipeline(hf_dir: Path) -> None:
    """Adapt every *.parquet shard in hf_dir, then score the full raw set.

    Idempotent on re-run against the same hf_dir: adaptation overwrites
    per-shard files with identical article_ids; scoring appends a new
    pass with a fresh score_date.
    """
    config.ensure_dirs()
    shards = sorted(hf_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no *.parquet shards in {hf_dir}")
    for shard in shards:
        adapter.write_adapted(shard)
    raw = ingest.load_news_raw()
    scored = score.score_with_vader(raw)
    score.write_scores(scored)