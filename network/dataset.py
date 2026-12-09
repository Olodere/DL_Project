"""Feature construction and per-date batching for the network models.

  - Each batch is one trading date
  - X shape: (N_tickers, window, D) float32
  - y shape: (N_tickers,) float32, NaN where exists_next_day=False
  - mask shape: (N_tickers,) bool; only mask=True rows enter the loss

  - make_batches(...) -> list[dict]
  - make_loader(...) -> DataLoader: idiomatic training interface. 
        Each DataLoader step yields exactly one date's batch 

The window is N consecutive panel rows for a given ticker, which equals
N consecutive trading days when the ticker was continuously in universe.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from market_data import config


FEATURE_COLS: list[str] = [
    "ret_1d_log_lag1",
    "ret_1d_log_lag2",
    "ret_1d_log_lag3",
    "ret_1d_log_lag5",
    "ret_1d_log_lag10",
    "vol_20d",
    "log_dollar_vol_60d",
    "sent_mean_news",
    "sent_count_news",
    "days_since_news_capped",
    "has_news",
]

BINARY_COLS: frozenset[str] = frozenset({"has_news"})

TARGET_COL = "ret_next_1d_log"
MASK_COL = "exists_next_day"


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def select_top_tickers(
    panel: pd.DataFrame, n: int | None
) -> list[str] | None:
    """Top-n tickers by median 60d dollar volume. None means all."""
    if n is None:
        return None
    return (
        panel.groupby("ticker")["dollar_vol_60d_median"]
             .median()
             .sort_values(ascending=False)
             .head(n)
             .index.tolist()
    )

def build_features(
    panel: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    tickers: Iterable[str] | None = None,
    days_since_cap: int = 20,
) -> pd.DataFrame:
    """Long feature DataFrame keyed by (date, ticker).

    Adds lagged returns, log dollar volume, capped days_since_news,
    and integer has_news to panel columns. Merges in the target and
    mask from targets. Rows where ticker is in `tickers` (if given)
    only.
    """
    needed = ["date", "ticker", "ret_1d_log", "vol_20d",
              "dollar_vol_60d_median", "sent_mean_news",
              "sent_count_news", "days_since_news", "has_news"]
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing columns: {missing}")

    df = panel[needed].copy()
    if tickers is not None:
        df = df[df["ticker"].isin(list(tickers))]

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker")["ret_1d_log"]
    for lag in (1, 2, 3, 5, 10):
        df[f"ret_1d_log_lag{lag}"] = g.shift(lag).astype("float64")

    dvm = df["dollar_vol_60d_median"].astype("float64").clip(lower=1.0)
    df["log_dollar_vol_60d"] = np.log(dvm)

    df["days_since_news_capped"] = (
        df["days_since_news"].astype("Float64")
          .fillna(days_since_cap).clip(upper=days_since_cap)
          .astype("int64")
    )

    df["has_news"] = df["has_news"].astype("int64")

    for col in ("sent_mean_news", "sent_count_news", "vol_20d", "ret_1d_log"):
        if col in df.columns:
            df[col] = df[col].astype("float64")

    t = targets[["date", "ticker", TARGET_COL, MASK_COL]].copy()
    t[TARGET_COL] = t[TARGET_COL].astype("float64")
    df = df.merge(t, on=["date", "ticker"], how="left")
    df[MASK_COL] = df[MASK_COL].fillna(False).astype(bool)

    return df


def split_features(
    features: pd.DataFrame,
    splits: dict[str, tuple[str, str]] = config.SPLITS,
) -> dict[str, pd.DataFrame]:
    """Return {name: subset} filtered by date range."""
    out: dict[str, pd.DataFrame] = {}
    for name, (start, end) in splits.items():
        s = pd.Timestamp(start)
        e = pd.Timestamp(end)
        out[name] = features.loc[
            (features["date"] >= s) & (features["date"] <= e)
        ].reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def fit_normalizer(
    train_features: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
) -> pd.DataFrame:
    """Per-feature mean/std over non-NaN rows of the training set.

    Binary columns get (mean=0, std=1) so apply_normalizer is a no-op
    for them. Columns with zero variance or fewer than 2 non-NaN
    values also get std=1 to avoid division by zero.
    """
    rows = []
    for col in feature_cols:
        if col in BINARY_COLS:
            rows.append({"feature": col, "mean": 0.0, "std": 1.0})
            continue
        s = train_features[col].to_numpy(dtype=np.float64)
        valid = s[~np.isnan(s)]
        if len(valid) == 0:
            mean, std = 0.0, 1.0
        else:
            mean = float(valid.mean())
            std = float(valid.std(ddof=0)) if len(valid) > 1 else 1.0
            if std < 1e-6 or not np.isfinite(std):
                std = 1.0
        rows.append({"feature": col, "mean": mean, "std": std})
    return pd.DataFrame(rows).set_index("feature")


def apply_normalizer(
    features: pd.DataFrame,
    normalizer: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
) -> pd.DataFrame:
    """
    Binary cols are cast to float32. 
    
    Non-binary cols:
    (x - mean) / std,  NaN -> 0 
    """
    out = features.copy()
    for col in feature_cols:
        mean = float(normalizer.loc[col, "mean"])
        std = float(normalizer.loc[col, "std"])
        if col in BINARY_COLS:
            out[col] = out[col].astype("float32")
        else:
            z = (out[col].astype("float64") - mean) / std
            out[col] = z.fillna(0.0).astype("float32")
    return out


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

def make_batches(
    features: pd.DataFrame,
    *,
    feature_cols: list[str] = FEATURE_COLS,
    window: int = 60,
    target_col: str = TARGET_COL,
    mask_col: str = MASK_COL,
    date_range: tuple[str, str] | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Group features into per-date windowed batches (numpy)

    Only (date, ticker) pairs where the ticker has at least `window`
    rows of history up to that date produce a sample. If date_range
    is given, only dates within it produce batches; history lookup
    uses the full features frame, so the first in-range date still
    gets a full window when enough pre-range history exists.

    Batch dict keys: date (pd.Timestamp), X (N, window, D) float32,
    y (N,) float32, mask (N,) bool, tickers (N,) object.
    """
    per_ticker = _index_by_ticker(features, feature_cols, target_col, mask_col)

    if date_range is not None:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        in_range = features.loc[
            (features["date"] >= start) & (features["date"] <= end),
            "date",
        ]
        iter_dates = sorted(in_range.unique())
    else:
        iter_dates = sorted(features["date"].unique())

    from tqdm.auto import tqdm
    batches: list[dict] = []
    iter_dates = tqdm(
        iter_dates, desc="  batching", unit="date",
        leave=False, disable=not verbose, mininterval=0.5,
    )
    for d in iter_dates:
        X_list, y_list, m_list, tkr_list = [], [], [], []
        for ticker, arr in per_ticker.items():
            pos = _position_of(arr["dates"], d)
            if pos is None or pos < window - 1:
                continue
            X_list.append(arr["X"][pos - window + 1 : pos + 1])
            y_list.append(arr["y"][pos])
            m_list.append(arr["mask"][pos])
            tkr_list.append(ticker)
        if not X_list:
            continue
        batches.append({
            "date":    pd.Timestamp(d),
            "X":       np.stack(X_list, axis=0),
            "y":       np.array(y_list, dtype=np.float32),
            "mask":    np.array(m_list, dtype=bool),
            "tickers": np.array(tkr_list, dtype=object),
        })
        if verbose and len(batches) % 50 == 0:
            iter_dates.set_postfix(batches=len(batches))
    return batches


def make_loader(
    features: pd.DataFrame,
    *,
    feature_cols: list[str] = FEATURE_COLS,
    window: int = 60,
    target_col: str = TARGET_COL,
    mask_col: str = MASK_COL,
    date_range: tuple[str, str] | None = None,
    verbose: bool = False,
) -> DataLoader:
    """DataLoader yielding one per-date batch per step.
    """
    batches = make_batches(
        features,
        feature_cols=feature_cols,
        window=window,
        target_col=target_col,
        mask_col=mask_col,
        date_range=date_range,
        verbose=verbose,
    )
    return DataLoader(
        _BatchDataset(batches),
        batch_sampler=_OnePerBatchSampler(len(batches)),
        num_workers=0,
        pin_memory=False,
        collate_fn=_to_tensors,
    )


# ---------------------------------------------------------------------------
# DataLoader internals
# ---------------------------------------------------------------------------

class _BatchDataset:
    """Dataset over pre-assembled per-date batches.

    __getitem__ returns one date's batch dict. Paired with
    _OnePerBatchSampler, each DataLoader step yields exactly one
    batch. This is a thin adapter so the DataLoader interface is
    uniform; it does not add sampling or shuffling.
    """
    def __init__(self, batches: list[dict]):
        self._batches = batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, i: int) -> dict:
        return self._batches[i]


class _OnePerBatchSampler:
    """Yields [i] for i in 0..n-1. Each DataLoader step is one date."""
    def __init__(self, n: int):
        self._n = n

    def __iter__(self):
        for i in range(self._n):
            yield [i]

    def __len__(self) -> int:
        return self._n


def _to_tensors(batch_list: list[dict]) -> dict:
    """Convert numpy arrays in the single batch to torch tensors."""
    assert len(batch_list) == 1
    b = batch_list[0]
    return {
        "date":    b["date"],
        "X":       torch.from_numpy(b["X"]),
        "y":       torch.from_numpy(b["y"]),
        "mask":    torch.from_numpy(b["mask"]),
        "tickers": b["tickers"],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _index_by_ticker(
    features: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    mask_col: str,
) -> dict[str, dict]:
    df = features.sort_values(["ticker", "date"]).reset_index(drop=True)
    out: dict[str, dict] = {}
    for ticker, sub in df.groupby("ticker", sort=False):
        out[str(ticker)] = {
            "dates": sub["date"].to_numpy(dtype="datetime64[ns]"),
            "X":     sub[feature_cols].to_numpy(dtype=np.float32),
            "y":     sub[target_col].to_numpy(dtype=np.float32),
            "mask":  sub[mask_col].to_numpy(dtype=bool),
        }
    return out


def _position_of(sorted_dates: np.ndarray, target) -> int | None:
    target_np = pd.Timestamp(target).to_datetime64()
    pos = int(np.searchsorted(sorted_dates, target_np, side="left"))
    if pos < len(sorted_dates) and sorted_dates[pos] == target_np:
        return pos
    return None