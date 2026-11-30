from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, io


def compute_universe(
    *,
    prices_path: Path | None = None,
    tickers_path: Path | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Compute the daily tradeable universe from prices_raw + tickers

    Writes data/meta/universe.parquet 
    Paths default to config(override for tests)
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

    top_n = config.UNIVERSE["top_n"]
    df["is_tradeable"] = (
        df["rank_by_liquidity"].le(top_n).fillna(False).astype(bool)
    )

    out = (
        df[["date", "ticker", "is_tradeable", "rank_by_liquidity"]]
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    out["as_of"] = pd.Timestamp.now(tz="UTC").tz_localize(None)

    io.write_table(out, "universe", path=out_path, force=True)
    return out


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
    dv = df["close_adj"] * df["volume"]
    df = df.copy()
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


def _dense_rank_by_date(
    df: pd.DataFrame, eligible: pd.Series
) -> pd.Series:
    masked = df["dv_60d_median"].where(eligible)
    ranked = masked.groupby(df["date"]).rank(method="dense", ascending=False)
    return ranked.astype("Int64")