"""Pure evaluation functions on prediction DataFrames.

A prediction DataFrame has columns: date, ticker, pred, y, mask.
Both evaluate.predict (for torch models) and baseline.ridge_predictions
produce this shape, so all metrics below are model-agnostic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def predict(model, loader, device="cpu") -> pd.DataFrame:
    """Run model over loader
    
    return predictions DataFrame."""
    model.eval()
    device = torch.device(device) if isinstance(device, str) else device
    preds, ys, masks, dates, tickers = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["X"].to(device)
            preds.append(model(x).detach().cpu().numpy())
            ys.append(batch["y"].numpy())
            masks.append(batch["mask"].numpy())
            dates.extend([batch["date"]] * len(batch["tickers"]))
            tickers.extend(batch["tickers"].tolist())
    if not preds:
        return pd.DataFrame({
            "date":   pd.Series([], dtype="datetime64[ns]"),
            "ticker": pd.Series([], dtype="object"),
            "pred":   pd.Series([], dtype="float32"),
            "y":      pd.Series([], dtype="float32"),
            "mask":   pd.Series([], dtype="bool"),
        })
    return pd.DataFrame({
        "date":   dates,
        "ticker": tickers,
        "pred":   np.concatenate(preds),
        "y":      np.concatenate(ys),
        "mask":   np.concatenate(masks),
    })


def per_date_ic(pred_df: pd.DataFrame, *, min_rows: int = 2) -> pd.Series:
    """Spearman IC per date, indexed by date

    Dates with fewer than min_rows valid samples, or with zero
    variance in pred or y, are skipped (Spearman is undefined there).
    """
    from scipy.stats import spearmanr
    if pred_df.empty:
        return pd.Series(dtype="float64", name="ic")
    masked = pred_df[pred_df["mask"]].dropna(subset=["pred", "y"])
    if masked.empty:
        return pd.Series(dtype="float64", name="ic")
    out: dict = {}
    for d, sub in masked.groupby("date"):
        if len(sub) < min_rows:
            continue
        if sub["pred"].nunique() < 2 or sub["y"].nunique() < 2:
            continue
        ic, _ = spearmanr(sub["pred"].values, sub["y"].values)
        if np.isnan(ic):
            continue
        out[d] = float(ic)
    if not out:
        return pd.Series(dtype="float64", name="ic")
    return pd.Series(out, name="ic").sort_index()


def mean_ic(pred_df: pd.DataFrame, *, min_rows: int = 2) -> float:
    s = per_date_ic(pred_df, min_rows=min_rows)
    if s.empty:
        return float("nan")
    return float(s.mean())


def rmse(pred_df: pd.DataFrame) -> float:
    masked = pred_df[pred_df["mask"]].dropna(subset=["pred", "y"])
    if masked.empty:
        return float("nan")
    return float(np.sqrt(((masked["pred"] - masked["y"]) ** 2).mean()))


def decile_spread(pred_df: pd.DataFrame, *, n: int = 10) -> pd.DataFrame:
    """Mean target return by prediction decile, pooled across dates.

    Dates with fewer than n valid rows are dropped.
    Returns [decile, mean_y, count] (empty if no date qualified).
    """
    masked = pred_df[pred_df["mask"]].dropna(subset=["pred", "y"])
    parts = []
    for _, sub in masked.groupby("date"):
        if len(sub) < n:
            continue
        sub = sub.copy()
        sub["decile"] = pd.qcut(
            sub["pred"].rank(method="first"), n, labels=False
        )
        parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=["decile", "mean_y", "count"])
    combined = pd.concat(parts, ignore_index=True)
    return (
        combined.groupby("decile")["y"]
                .agg(mean_y="mean", count="size")
                .reset_index()
    )