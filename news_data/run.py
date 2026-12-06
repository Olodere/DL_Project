"""One-command news pipeline: adapt HF shards → score → write to data/raw/.

Entry points:
    python -m news_data.run <hf_dir>
    from news_data.run import run_pipeline
    run_pipeline(Path("..."))
"""
from __future__ import annotations

import sys
from pathlib import Path

from market_data import config, ingest
from . import adapter, score


def run_pipeline(
    hf_dir: Path,
    *,
    raw_dir: Path | None = None,
    scored_dir: Path | None = None,
    shard_glob: str = "*.parquet",
) -> dict[str, int]:
    """Adapt every shard in hf_dir, then score the full raw set.

    Returns a summary dict: {"shards": n, "raw_rows": n, "scored_rows": n}.
    Idempotent on re-run against the same hf_dir:
      - adapter overwrites per-shard files (deterministic article_ids)
      - score appends a new pass (unique key includes score_date)
    """
    hf_dir = Path(hf_dir)
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"hf_dir not a directory: {hf_dir}")

    shards = sorted(hf_dir.glob(shard_glob))
    if not shards:
        raise FileNotFoundError(
            f"no parquet shards matching {shard_glob!r} in {hf_dir}"
        )

    raw_dir = Path(raw_dir) if raw_dir else config.RAW_NEWS_RAW
    scored_dir = Path(scored_dir) if scored_dir else config.RAW_NEWS_SCORED
    raw_dir.mkdir(parents=True, exist_ok=True)
    scored_dir.mkdir(parents=True, exist_ok=True)

    for shard in shards:
        adapter.write_adapted(shard, out_dir=raw_dir)

    raw = ingest.load_news_raw(path=raw_dir)
    scores = score.score_with_vader(raw)
    score.write_scores(scores, out_dir=scored_dir)

    return {
        "shards": len(shards),
        "raw_rows": len(raw),
        "scored_rows": len(scores),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python -m news_data.run <hf_shard_dir>", file=sys.stderr)
        raise SystemExit(2)
    summary = run_pipeline(Path(sys.argv[1]))
    print(f"news_data.run: {summary}")