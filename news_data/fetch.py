"""Fetch a sample of Hugging Face news for local scoring.

The fetch is a one-time data-sourcing step: stream the corpus,
filter to a recent window, save one parquet. Everything downstream
(adapt, score) consumes the parquet via news_data.run.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

HF_REPO = "Brianferrell787/financial-news-multisource"


def get_hf_token() -> str:
    """Look for token in hf-token.log, then HF_TOKEN / HUGGINGFACE_TOKEN env vars."""
    token_path = Path("hf-token.log")
    if token_path.exists():
        tok = token_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    for var in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(var)
        if v:
            return v.strip()
    raise RuntimeError(
        "No HF token. Create hf-token.log with your token, or set HF_TOKEN."
    )


def fetch_hf_sample(
    *,
    repo: str = HF_REPO,
    out_path: Path,
    target_rows: int = 20_000,
    min_year: int = 2016,
    max_iters: int = 200_000,
) -> Path:
    """Stream a recent slice of the HF corpus and save it as one parquet.

    If the dataset is chronologically ordered (old data first) and the
    min_year filter yields <100 rows, raises with a hint to use a
    specific shard via hf_hub_download.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("run: pip install datasets huggingface_hub")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token = get_hf_token()
    print(f"fetch: streaming {repo}...")
    ds = load_dataset(repo, split="train", streaming=True, token=token)

    rows: list[dict] = []
    iters = 0
    for row in ds:
        iters += 1
        if iters > max_iters:
            break
        d = row.get("date")
        if d is None:
            continue
        try:
            if pd.Timestamp(d).year < min_year:
                continue
        except Exception:
            continue
        rows.append(row)
        if len(rows) >= target_rows:
            break

    if len(rows) < 100:
        raise RuntimeError(
            f"fetch: only {len(rows)} rows in {min_year}+ after {iters} iterations. "
            f"Dataset may be chronologically ordered. Try a specific shard with "
            f"hf_hub_download, or increase max_iters."
        )

    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(f"fetch: saved {len(df):,} rows to {out_path}")
    print(f"fetch: date range {df['date'].min()} .. {df['date'].max()}")
    return out_path