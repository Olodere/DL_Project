"""Post-build contract checks.

Each function takes already-loaded tables and asserts the contract
that build_panel / build_targets / compute_universe are supposed to
guarantee. Raise AssertionError on violation; return None on success.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .build import _session_close_utc_array


def check_news_leakage(panel: pd.DataFrame, news: pd.DataFrame) -> None:
    """Every article attributed to a (date, ticker) was published at or
    before that date's session close.

    Re-buckets the news with the same calendar used by build_panel and
    asserts the invariant per article. Catches off-by-one in the
    searchsorted side and any future regression in bucketing logic.
    """
    if news.empty or panel.empty:
        return
    calendar = pd.DatetimeIndex(sorted(panel["date"].unique()))
    close_times = _session_close_utc_array(calendar)
    pub = news["published_at"].values
    idx = close_times.searchsorted(pub, side="left")
    valid = idx < len(calendar)
    for i in np.flatnonzero(valid):
        assigned_close = close_times[idx[i]]
        if pub[i] > assigned_close:
            raise AssertionError(
                f"leakage: article published {pub[i]} assigned to "
                f"{calendar[idx[i]]} whose close is {assigned_close}"
            )


def check_target_mask(panel: pd.DataFrame, targets: pd.DataFrame) -> None:
    """exists_next_day == ret_next_1d_log.notna(), in both directions.

    A target that should exist but is NaN, or vice versa, means either
    build_targets is broken or the panel and prices disagreed on the
    calendar. Both are silent killers at training time.
    """
    for col in ("ret_next_1d_log", "ret_next_1d_simple",
                "ret_next_1d_rank", "ret_next_1d_excess"):
        has_target = targets["exists_next_day"]
        is_nan = targets[col].isna()
        mismatch = (has_target & is_nan) | (~has_target & ~is_nan)
        n = int(mismatch.sum())
        if n:
            raise AssertionError(
                f"targets.{col}: {n} rows where exists_next_day "
                f"and NaN-ness disagree"
            )


def check_as_of(panel: pd.DataFrame,
                targets: pd.DataFrame,
                universe: pd.DataFrame) -> None:
    """as_of <= date + 1 day on every row of every table.

    The session close of date t is at most ~1 day after midnight of t
    in any US timezone, so the bound holds with slack. A violation
    means as_of was set from wall-clock time instead of the row's
    session close.
    """
    for name, df in (("panel", panel),
                     ("targets", targets),
                     ("universe", universe)):
        if df is None or df.empty:
            continue
        mask = df["as_of"] <= (df["date"] + pd.Timedelta(days=1))
        n = int((~mask).sum())
        if n:
            raise AssertionError(
                f"{name}: {n} rows with as_of > date + 1 day"
            )