"""Ridge baseline on the same features used by the DL models.

Requires features produced by dataset.apply_normalizer. 
    Features must be NaN-free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .dataset import FEATURE_COLS, MASK_COL, TARGET_COL


def fit_ridge(
    features: pd.DataFrame,
    splits: dict[str, tuple[str, str]],
    *,
    target_col: str = TARGET_COL,
    mask_col: str = MASK_COL,
    feature_cols: list[str] = FEATURE_COLS,
    alpha: float = 1.0,
) -> Ridge:
    """Fit Ridge on the train split. NaN in features raises."""
    train_df = _split(features, splits["train"])
    train_masked = train_df[train_df[mask_col] & train_df[target_col].notna()]
    if len(train_masked) == 0:
        raise ValueError("no training rows with valid target after split/mask")

    X = train_masked[feature_cols].to_numpy(dtype=np.float64)
    if np.isnan(X).any():
        raise ValueError(
            "features contain NaN; call apply_normalizer before fit_ridge"
        )
    y = train_masked[target_col].to_numpy(dtype=np.float64)

    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def ridge_predictions(
    features: pd.DataFrame,
    splits: dict[str, tuple[str, str]],
    model: Ridge,
    *,
    split_name: str = "test",
    target_col: str = TARGET_COL,
    mask_col: str = MASK_COL,
    feature_cols: list[str] = FEATURE_COLS,
) -> pd.DataFrame:
    """Return prediction DataFrame in the format evaluation expects."""
    df = _split(features, splits[split_name])
    if df.empty:
        return pd.DataFrame(columns=["date", "ticker", "pred", "y", "mask"])
    X = df[feature_cols].to_numpy(dtype=np.float64)
    if np.isnan(X).any():
        raise ValueError(
            "features contain NaN; call apply_normalizer before ridge_predictions"
        )
    preds = model.predict(X)
    return pd.DataFrame({
        "date":   df["date"].values,
        "ticker": df["ticker"].values,
        "pred":   preds.astype(np.float32),
        "y":      df[target_col].to_numpy(dtype=np.float32),
        "mask":   df[mask_col].to_numpy(dtype=bool),
    })


def _split(df: pd.DataFrame, rng: tuple[str, str]) -> pd.DataFrame:
    start, end = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
    return df.loc[
        (df["date"] >= start) & (df["date"] <= end)
    ].reset_index(drop=True)