from __future__ import annotations

import io as _io
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd
import yfinance as yf

from . import config, io


### NASDAQ Trader FTP
NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL  = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
_HTTP_UA = "market_data/1.0"


def _http_get(url: str, timeout: float = 30.0) -> str:
    req = Request(url, headers={"User-Agent": _HTTP_UA})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_pipe_file(text: str, symbol_col: str) -> pd.DataFrame:
    df = pd.read_csv(_io.StringIO(text), sep="|", dtype=str)
    if symbol_col not in df.columns:
        raise ValueError(
            f"expected {symbol_col!r} column; got {list(df.columns)}"
        )
    df = df[df[symbol_col].notna()]
    df = df[~df[symbol_col].str.contains("File Creation Time", na=False)]
    return df.reset_index(drop=True)

def _not_excluded_by_name(
    df: pd.DataFrame, name_col: str, patterns: list[str]
) -> pd.Series:
    excluded = pd.Series(False, index=df.index)
    names = df[name_col].fillna("").str.lower()
    for pat in patterns:
        excluded |= names.str.contains(pat, regex=False)
    return ~excluded


def fetch_candidate_tickers() -> list[str]:
    """Return candidate yfinance format tickers from NASDAQ + other-listed
    """
    df_nasdaq = _parse_pipe_file(_http_get(NASDAQ_LISTED_URL), "Symbol")
    df_other  = _parse_pipe_file(_http_get(OTHER_LISTED_URL), "ACT Symbol")

    allowed  = config.UNIVERSE["allowed_exchanges"]
    patterns = config.UNIVERSE["exclude_name_patterns"]

    nasdaq_mask = (
        df_nasdaq["Test Issue"].str.upper().eq("N")
        & df_nasdaq["ETF"].str.upper().eq("N")
        & _not_excluded_by_name(df_nasdaq, "Security Name", patterns)
    )
    other_mask = (
        df_other["Test Issue"].str.upper().eq("N")
        & df_other["ETF"].str.upper().eq("N")
        & df_other["Exchange"].isin(allowed)
        & _not_excluded_by_name(df_other, "Security Name", patterns)
    )

    nasdaq_sym = df_nasdaq.loc[nasdaq_mask, "Symbol"]
    other_sym  = df_other.loc[other_mask, "ACT Symbol"]

    symbols = pd.concat([nasdaq_sym, other_sym]).dropna().astype(str)
    symbols = symbols[symbols.str.len() > 0]
    symbols = symbols.str.replace(".", "-", regex=False)
    symbols = symbols.str.replace("/", "-", regex=False)
    return list(dict.fromkeys(symbols.tolist()))


def _download_batch(
    tickers: list[str],
    start: str,
    end: str,
    max_retries: int = 4,
    base_delay: float = 2.0,
) -> pd.DataFrame:
    """yf.download for a batch

    Returns a long-format DataFrame in prices_raw shape (without as_of)
    """
    import random

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            raw = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                auto_adjust=True,
                actions=False,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:
            last_exc = e
            delay = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
            time.sleep(delay)
            continue

        if raw is None or raw.empty:
            return pd.DataFrame(columns=list(config.SCHEMAS["prices_raw"].keys()))

        return _melt_download(raw, tickers)

    raise RuntimeError(
        f"yf.download failed after {max_retries} attempts: {last_exc!r}"
    )

def _melt_download(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Flatten yf.download's MultiIndex (ticker, field) into long format"""
    # Turn different formats into flat MultiIndex
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns.names = ["ticker", "field"]
    else:
        if len(tickers) != 1:
            raise ValueError(
                f"single-ticker frame for {len(tickers)} tickers: {tickers[:3]}..."
            )
        raw = raw.copy()
        raw.columns = pd.MultiIndex.from_product(
            [[tickers[0]], raw.columns],
            names=["ticker", "field"],
        )

    # Completeness check
    wanted = {"Open", "High", "Low", "Close", "Volume"}
    present_fields = set(raw.columns.get_level_values("field"))
    if not wanted.issubset(present_fields):
        missing = wanted - present_fields
        raise ValueError(f"yf.download returned missing fields: {sorted(missing)}")

    long = (
        raw.stack(level="ticker", future_stack=True)
        .reset_index()
        .rename(
            columns={
                "Date": "date",
                "ticker": "ticker",
                "Open": "open_adj",
                "High": "high_adj",
                "Low": "low_adj",
                "Close": "close_adj",
                "Volume": "volume",
            }
        )
    )

    # Type normalization
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None)
    long["ticker"] = long["ticker"].astype("string")
    for c in ("open_adj", "high_adj", "low_adj", "close_adj", "volume"):
        long[c] = pd.to_numeric(long[c], errors="coerce")

    # Drop rows with all-nan OHLC 
    ohlc = ["open_adj", "high_adj", "low_adj", "close_adj"]
    long = long.dropna(subset=ohlc, how="all").reset_index(drop=True)

    return long[[
        "date", "ticker",
        "open_adj", "high_adj", "low_adj", "close_adj", "volume",
    ]]

def pull_prices(
    tickers: list[str] | None = None,
    start: str = config.HISTORY_START,
    end: str = config.HISTORY_END,
    batch_size: int = 100,
    *,
    force: bool = False, #overwrite an existing pull file
) -> Path:
    """Download adjusted daily OHLCV and write one prices_raw file

    Returns path of the written parquet
    """
    config.ensure_dirs()

    if tickers is None:
        tickers = fetch_candidate_tickers()
    if not tickers:
        raise ValueError("pull_prices: no tickers supplied or discovered")

    pull_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    as_of = pd.Timestamp.now(tz="UTC").tz_localize(None)
    out_path = config.RAW_PRICES / f"{pull_date}.parquet"

    frames: list[pd.DataFrame] = []
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
    for batch in batches:
        df = _download_batch(batch, start, end)
        if not df.empty:
            frames.append(df)

    if not frames:
        return out_path

    combined = pd.concat(frames, ignore_index=True)
    combined["as_of"] = as_of

    io.write_table(combined, "prices_raw", path=out_path, force=force)
    return out_path
