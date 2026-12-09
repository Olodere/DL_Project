from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config, ingest, io


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------

def compute_universe(
    *,
    prices_path: Path | None = None,
    tickers_path: Path | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Compute the daily tradeable universe from prices_raw + tickers.

    Eligibility (all must hold): close_adj >= min_price_usd,
    60-observation median dollar volume >= min_dollar_vol_60d_usd,
    ticker present in tickers.parquet with an allowed exchange code.
    Name-pattern exclusion is applied upstream by fetch_candidate_tickers().

    Dollar volume is close_adj * volume: split adjustment is monotone
    within a ticker, so cross-date ranking is preserved; cross-ticker
    it is a proxy, not literal dollars.

    as_of is the session close of the row's date (UTC-naive).
    """
    prices = io.read_table("prices_raw", path=prices_path or config.RAW_PRICES)
    if prices.empty:
        raise ValueError("prices_raw is empty; cannot compute universe")

    tickers = _load_tickers(tickers_path or config.TICKERS_PATH)
    if tickers.empty:
        raise ValueError("tickers is empty; cannot compute universe")

    df = _dedupe_prices(prices)
    df = _attach_dollar_volume(df)
    df = df.merge(tickers[["ticker", "exchange"]], on="ticker", how="left")

    eligible = _eligibility_mask(df)
    df["rank_by_liquidity"] = _dense_rank_by_date(df, eligible)
    df["is_tradeable"] = (
        df["rank_by_liquidity"].le(config.UNIVERSE["top_n"]).fillna(False).astype(bool)
    )

    out = (
        df[["date", "ticker", "is_tradeable", "rank_by_liquidity"]]
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    out["as_of"] = _session_close_utc_series(out["date"])

    io.write_table(out, "universe", path=out_path, force=True)
    return out


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

def build_panel(
    *,
    prices_path: Path | None = None,
    tickers_path: Path | None = None,
    universe_path: Path | None = None,
    news_raw_path: Path | None = None,
    news_scored_path: Path | None = None,
    out_path: Path | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Build the long daily panel: one row per (date, ticker) in universe.

    Sentiment is bucketed prev_close_to_close: an article belongs to
    trading day t iff published_at is in (close_{t-1}, close_t] in market
    time. Articles published after the last session close are dropped.

    Price features are computed on the full per-ticker history before
    universe filtering, so warm-up windows are not truncated by
    universe-membership changes.

    Absent sentiment: count=0 (int64), has=False, mean/dispersion=NaN
    (Float64). NaN is not zero — "neutral" and "no articles" must be
    distinguishable.

    as_of is the session close of the row's date (UTC-naive).
    """
    from tqdm.auto import tqdm

    phases = [
        "load prices", "price features", "load universe", "merge universe",
        "attach tickers", "load news", "aggregate sentiment",
        "attach days-since", "finalize", "write",
    ]
    bar = tqdm(phases, desc="panel", unit="phase", disable=not verbose)

    bar.set_description("panel: load prices")
    prices = _dedupe_prices(
        io.read_table("prices_raw", path=prices_path or config.RAW_PRICES)
    )
    bar.update(1)

    bar.set_description("panel: price features")
    prices = _attach_panel_price_features(prices)
    bar.update(1)

    bar.set_description("panel: load universe")
    universe = io.read_table(
        "universe", path=universe_path or config.UNIVERSE_PATH
    )
    universe = universe.loc[universe["is_tradeable"], ["date", "ticker"]]
    bar.update(1)

    bar.set_description("panel: merge universe")
    base = prices.merge(universe, on=["date", "ticker"], how="inner")
    if base.empty:
        raise ValueError("panel base is empty — check universe coverage")
    base = base.sort_values(["ticker", "date"]).reset_index(drop=True)
    bar.update(1)

    bar.set_description("panel: attach tickers")
    tickers = _load_tickers(tickers_path or config.TICKERS_PATH)
    base = base.merge(
        tickers[["ticker", "sector", "industry"]], on="ticker", how="left"
    )
    bar.update(1)

    bar.set_description("panel: load news")
    news = ingest.load_news_for_panel(
        raw_path=news_raw_path, scored_path=news_scored_path
    )
    bar.update(1)

    bar.set_description("panel: aggregate sentiment")
    sentiment = _aggregate_sentiment(news, base)
    base = base.merge(sentiment, on=["date", "ticker"], how="left")
    for col in ("sent_count_news", "sent_count_social"):
        base[col] = base[col].fillna(0).astype("int64")
    base["has_news"] = base["sent_count_news"] > 0
    base["has_social"] = base["sent_count_social"] > 0
    bar.update(1)

    bar.set_description("panel: attach days-since")
    base = _attach_days_since(base)
    bar.update(1)

    bar.set_description("panel: finalize")
    base["is_tradeable"] = True
    base["as_of"] = _session_close_utc_series(base["date"])
    schema_cols = list(config.SCHEMAS["panel"].keys())
    missing = [c for c in schema_cols if c not in base.columns]
    if missing:
        raise ValueError(f"panel: missing columns before write: {missing}")
    out = (
        base[schema_cols]
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    bar.update(1)

    bar.set_description("panel: write")
    io.write_table(out, "panel", partition_by="year", path=out_path)
    bar.update(1)
    bar.close()
    return out


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def build_targets(
    *,
    panel_path: Path | None = None,
    prices_path: Path | None = None,
    out_path: Path | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Build next-day return targets keyed by (date, ticker).

    Uses the global market calendar from prices_raw, not per-ticker
    trading days: a halted ticker has exists_next_day=False and NaN
    returns rather than a return to its own next trading day.

    Universe membership on t+1 is not required for exists_next_day:
    the target exists whenever t+1's close is computable.

    as_of is the session close of the row's date (UTC-naive).
    """
    from tqdm.auto import tqdm

    phases = [
        "load panel", "load prices", "build calendar",
        "merge next close", "returns", "cross-sectional", "write",
    ]
    bar = tqdm(phases, desc="targets", unit="phase", disable=not verbose)

    bar.set_description("targets: load panel")
    panel = io.read_table("panel", path=panel_path or config.PANEL)
    bar.update(1)

    bar.set_description("targets: load prices")
    prices = _dedupe_prices(
        io.read_table("prices_raw", path=prices_path or config.RAW_PRICES)
    )
    bar.update(1)

    bar.set_description("targets: build calendar")
    calendar = pd.Index(sorted(prices["date"].unique()))
    next_of = pd.Series(calendar[1:].values, index=calendar[:-1])
    bar.update(1)

    bar.set_description("targets: merge next close")
    next_close = (
        prices[["date", "ticker", "close_adj"]]
        .rename(columns={"date": "next_date", "close_adj": "next_close_adj"})
    )
    out = panel[["date", "ticker", "close_adj"]].copy()
    out["next_date"] = out["date"].map(next_of)
    out = out.merge(next_close, on=["next_date", "ticker"], how="left")
    out["exists_next_day"] = out["next_close_adj"].notna()
    bar.update(1)

    bar.set_description("targets: returns")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = out["next_close_adj"] / out["close_adj"]
        out["ret_next_1d_simple"] = (
            (ratio - 1).where(out["exists_next_day"]).astype("Float64")
        )
        out["ret_next_1d_log"] = (
            np.log(ratio).where(out["exists_next_day"]).astype("Float64")
        )
    bar.update(1)

    bar.set_description("targets: cross-sectional")
    out["ret_next_1d_rank"] = (
        out.groupby("date")["ret_next_1d_log"].rank(pct=True).astype("Float64")
    )
    out["ret_next_1d_excess"] = (
        out["ret_next_1d_log"]
        - out.groupby("date")["ret_next_1d_log"].transform("mean")
    ).astype("Float64")
    out["as_of"] = _session_close_utc_series(out["date"])
    out = (
        out[list(config.SCHEMAS["targets"].keys())]
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    bar.update(1)

    bar.set_description("targets: write")
    io.write_table(out, "targets", partition_by="year", path=out_path)
    bar.update(1)
    bar.close()
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_tickers(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame({
            c: pd.Series([], dtype=d)
            for c, d in config.SCHEMAS["tickers"].items()
        })
    return io.read_table("tickers", path=path)


def _dedupe_prices(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values(["ticker", "date", "as_of"])
          .drop_duplicates(["ticker", "date"], keep="last")
          .reset_index(drop=True)
    )


def _attach_dollar_volume(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dv = df["close_adj"] * df["volume"]
    df["dv_60d_median"] = (
        dv.groupby(df["ticker"])
          .transform(lambda s: s.rolling(60, min_periods=60).median())
    )
    return df


def _eligibility_mask(df: pd.DataFrame) -> pd.Series:
    u = config.UNIVERSE
    exchange_ok = (
        df["exchange"].fillna("").isin(u["allowed_exchanges"]).astype(bool)
    )
    return (
        (df["close_adj"] >= u["min_price_usd"])
        & (df["dv_60d_median"].fillna(0.0) >= u["min_dollar_vol_60d_usd"])
        & exchange_ok
    )


def _dense_rank_by_date(df: pd.DataFrame, eligible: pd.Series) -> pd.Series:
    masked = df["dv_60d_median"].where(eligible)
    ranked = masked.groupby(df["date"]).rank(method="dense", ascending=False)
    return ranked.astype("Int64")


def _attach_panel_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    ratio = df["close_adj"] / df.groupby("ticker")["close_adj"].shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["ret_1d_log"] = np.log(ratio).astype("Float64")
        df["vol_20d"] = (
            df.groupby("ticker")["ret_1d_log"]
            .transform(lambda s: s.rolling(20, min_periods=20).std(ddof=0))
            .astype("Float64")
        )
        dv = df["close_adj"] * df["volume"]
        df["dollar_vol_60d_median"] = (
            dv.groupby(df["ticker"])
            .transform(lambda s: s.rolling(60, min_periods=60).median())
            .astype("Float64")
        )
    return df


def _aggregate_sentiment(news: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Bucket articles by (date, ticker, source_type) via prev_close_to_close."""
    out = base[["date", "ticker"]].copy()
    for stype in ("news", "social"):
        out[f"sent_mean_{stype}"] = pd.Series(np.nan, index=out.index, dtype="Float64")
        out[f"sent_count_{stype}"] = pd.Series(0, index=out.index, dtype="int64")
        out[f"sent_dispersion_{stype}"] = pd.Series(np.nan, index=out.index, dtype="Float64")

    if news.empty:
        return out

    calendar = pd.DatetimeIndex(sorted(base["date"].unique()))
    close_times = _session_close_utc_array(calendar)

    news = news.copy()
    pub_utc = news["published_at"].values
    idx = close_times.searchsorted(pub_utc, side="left")
    valid = idx < len(close_times)
    news = news.loc[valid].copy()
    idx = np.clip(idx[valid], 0, len(close_times) - 1)
    news["date"] = calendar[idx]

    for stype in ("news", "social"):
        sub = news[news["source_type"] == stype]
        if sub.empty:
            continue

        agg = sub.groupby(["date", "ticker"]).agg(
            **{
                f"sent_mean_{stype}":       ("sentiment_score", "mean"),
                f"sent_count_{stype}":      ("sentiment_score", "size"),
                f"sent_dispersion_{stype}": (
                    "sentiment_score",
                    lambda s: s.std(ddof=1) if len(s) >= 2 else np.nan,
                ),
            }
        ).reset_index()

        out = out.drop(columns=[
            f"sent_mean_{stype}",
            f"sent_count_{stype}",
            f"sent_dispersion_{stype}",
        ]).merge(agg, on=["date", "ticker"], how="left")

        out[f"sent_count_{stype}"] = (
            out[f"sent_count_{stype}"].fillna(0).astype("int64")
        )
        out[f"sent_mean_{stype}"] = out[f"sent_mean_{stype}"].astype("Float64")
        out[f"sent_dispersion_{stype}"] = (
            out[f"sent_dispersion_{stype}"].astype("Float64")
        )

    return out


def _attach_days_since(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    calendar = pd.DatetimeIndex(sorted(df["date"].unique()))
    date_pos = pd.Series(range(len(calendar)), index=calendar)
    df["_pos"] = df["date"].map(date_pos)
    for stype in ("news", "social"):
        mask = df[f"sent_count_{stype}"] > 0
        last = df["_pos"].where(mask)
        last = last.groupby(df["ticker"]).ffill()
        df[f"days_since_{stype}"] = (df["_pos"] - last).astype("Int64")
    return df.drop(columns=["_pos"])


def _session_close_utc_array(dates) -> np.ndarray:
    """Return session-close timestamps (UTC-naive numpy) for the given dates."""
    h, m = config.SESSION_TIMES["regular_close"]
    idx = pd.DatetimeIndex(dates)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    close_naive = idx.normalize() + pd.Timedelta(hours=h, minutes=m)
    close_market = close_naive.tz_localize(config.TZ_MARKET)
    return close_market.tz_convert("UTC").tz_localize(None).values


def _session_close_utc_series(dates: pd.Series) -> pd.Series:
    arr = _session_close_utc_array(dates)
    return pd.Series(arr, index=dates.index, dtype="datetime64[ns]")