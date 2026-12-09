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
    target_rows: int = 300_000,
    min_year: int = 2016,
    max_iters: int = 3_000_000,
    stride: int = 10,
    verbose: bool = True,
) -> Path:
    """Stream a strided sample of the HF corpus and save it as one parquet.

    Iterates up to max_iters rows; keeps every stride-th row whose date
    falls in min_year or later. Stops early if target_rows is reached
    before max_iters — set target_rows >= max_iters // stride to
    consume the full iteration budget.

    Because the corpus is chronologically ordered, max_iters directly
    controls the newest date reached: 3M rows typically reaches ~2020
    at current corpus density; 10M reaches ~2022+. The stride controls
    the sample density within that window, not the window itself.
    """
    from tqdm.auto import tqdm
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("run: pip install datasets huggingface_hub")

    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token = get_hf_token()
    print(f"fetch: streaming {repo} (max_iters={max_iters:,}, stride={stride})...")
    ds = load_dataset(repo, split="train", streaming=True, token=token)

    rows: list[dict] = []
    iters = 0
    kept = 0
    last_date = None

    bar = tqdm(
        total=max_iters, desc="hf fetch", unit="rows",
        unit_scale=True, disable=not verbose, leave=True,
    )
    for i, row in enumerate(ds):
        iters += 1
        if verbose:
            bar.update(1)
        if iters > max_iters:
            break
        if i % stride != 0:
            continue

        d = row.get("date")
        if d is None:
            continue
        try:
            ts = pd.Timestamp(d)
            if ts.year < min_year:
                continue
        except Exception:
            continue

        rows.append(row)
        kept += 1
        last_date = d

        if verbose and kept % 1000 == 0:
            bar.set_postfix(
                kept=f"{kept:,}",
                date=str(last_date)[:10] if last_date else "?",
            )

        if kept >= target_rows:
            break

    bar.close()

    if len(rows) < 100:
        raise RuntimeError(
            f"fetch: only {len(rows)} rows in {min_year}+ after {iters} iterations. "
            f"Dataset may be chronologically ordered. Increase max_iters, or "
            f"download specific shards with hf_hub_download."
        )

    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(f"fetch: saved {len(df):,} rows to {out_path}")
    print(f"fetch: iterated {iters:,}, kept {kept:,} (stride={stride})")
    print(f"fetch: date range {df['date'].min()} .. {df['date'].max()}")
    return out_path
