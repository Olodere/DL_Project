from __future__ import annotations

import io as _io
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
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
    """Return candidate yfinance-format tickers from NASDAQ + other-listed."""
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
    """Download one batch via yf.download and melt to long format."""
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
    """Flatten yf.download's MultiIndex (ticker, field) into long format."""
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

    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None)
    long["ticker"] = long["ticker"].astype("string")
    for c in ("open_adj", "high_adj", "low_adj", "close_adj", "volume"):
        long[c] = pd.to_numeric(long[c], errors="coerce")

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
    force: bool = False,
) -> Path:
    """Download adjusted daily OHLCV and write one prices_raw file.

    If tickers is None, candidates are fetched from NASDAQ Trader.
    Bad batches (after retries) are logged and skipped.

    Returns the path of the written parquet.
    """
    config.ensure_dirs()

    if tickers is None:
        print("pull_prices: fetching candidates from NASDAQ Trader...")
        tickers = fetch_candidate_tickers()
    if not tickers:
        raise ValueError("pull_prices: no tickers supplied or discovered")

    pull_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    as_of = pd.Timestamp.now(tz="UTC").tz_localize(None)
    out_path = config.RAW_PRICES / f"{pull_date}.parquet"

    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
    n_batches = len(batches)
    print(f"pull_prices: {len(tickers):,} tickers, {n_batches} batch(es)")

    frames: list[pd.DataFrame] = []
    failed = 0
    t_start = time.time()
    for i, batch in enumerate(batches, 1):
        try:
            df = _download_batch(batch, start, end)
        except Exception as e:
            failed += 1
            print(f"  [{i}/{n_batches}] batch failed: {e!r}")
            continue
        if not df.empty:
            frames.append(df)
        if i % 10 == 0 or i == n_batches:
            n_rows = sum(len(f) for f in frames)
            elapsed = time.time() - t_start
            print(f"  [{i}/{n_batches}] {n_rows:,} rows, {elapsed:.0f}s")

    if failed:
        print(f"pull_prices: {failed}/{n_batches} batches failed (skipped)")

    if not frames:
        print("pull_prices: no data collected; file not written")
        return out_path

    combined = pd.concat(frames, ignore_index=True)
    combined["as_of"] = as_of

    io.write_table(combined, "prices_raw", path=out_path, force=force)
    print(f"pull_prices: wrote {len(combined):,} rows to {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# News loaders
# ---------------------------------------------------------------------------

def load_news_raw(
    *, path: Path | None = None
) -> pd.DataFrame:
    """Load and validate noisy_unscored across all delivery files.

    Cross-file uniqueness on (article_id, ticker) is enforced

    Empty directory returns an empty frame
    """
    files = sorted((path or config.RAW_NEWS_RAW).glob("*.parquet"))
    if not files:
        return io.read_table("noisy_unscored")

    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)

    expected = set(config.SCHEMAS["noisy_unscored"])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"noisy_unscored: missing columns {missing}")

    if df["published_at"].isna().any():
        n = int(df["published_at"].isna().sum())
        raise ValueError(f"noisy_unscored: {n} null published_at")
    bad_src = ~df["source_type"].isin({"news", "social"})
    if bad_src.any():
        vals = df.loc[bad_src, "source_type"].unique().tolist()
        raise ValueError(f"noisy_unscored: invalid source_type {vals}")

    dup = df.duplicated(subset=["article_id", "ticker"], keep=False)
    if dup.any():
        raise ValueError(
            f"noisy_unscored: {int(dup.sum())} cross-file duplicate "
            f"(article_id, ticker) rows — check adapter idempotence"
        )

    return df


def load_news_scored(
    *, path: Path | None = None
) -> pd.DataFrame:
    """Load and validate cleaned_scored across all scoring-pass files.

    Does NOT dedupe on (article_id, ticker): multiple scoring passes
    are legal. The latest pass is resolved by load_news_for_panel.
    """
    files = sorted((path or config.RAW_NEWS_SCORED).glob("*.parquet"))
    if not files:
        return io.read_table("cleaned_scored")

    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)

    expected = set(config.SCHEMAS["cleaned_scored"])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"cleaned_scored: missing columns {missing}")

    if df["sentiment_score"].isna().any():
        raise ValueError("cleaned_scored: null sentiment_score")
    out_of_range = ~df["sentiment_score"].between(-1, 1)
    if out_of_range.any():
        n = int(out_of_range.sum())
        raise ValueError(f"cleaned_scored: {n} scores outside [-1, 1]")
    if df["score_date"].isna().any():
        raise ValueError("cleaned_scored: null score_date")

    return df


def load_news_for_panel(
    *, raw_path: Path | None = None, scored_path: Path | None = None
) -> pd.DataFrame:
    """Join raw news to its latest scoring pass per (article_id, ticker).

    Returns columns [published_at, ticker, sentiment_score, source_type]
    with published_at as UTC-naive datetime64[ns].

    Orphans (scored without raw) are counted and warned about but not
    raised — partner-side scoring of retracted articles is not our
    failure mode.
    """
    raw = load_news_raw(path=raw_path)
    scored = load_news_scored(path=scored_path)
    if raw.empty or scored.empty:
        return pd.DataFrame({
            "published_at":    pd.Series([], dtype="datetime64[ns]"),
            "ticker":          pd.Series([], dtype="string"),
            "sentiment_score": pd.Series([], dtype="float64"),
            "source_type":     pd.Series([], dtype="string"),
        })

    con = io.connect()
    con.register("raw", raw)
    con.register("scored", scored)

    latest = con.execute("""
        SELECT article_id, ticker, MAX(score_date) AS last_pass
        FROM scored
        GROUP BY article_id, ticker
    """).fetchdf()

    if latest.duplicated(subset=["article_id", "ticker"]).any():
        raise ValueError(
            "load_news_for_panel: duplicate latest pass — "
            "score_date tie within the same second? "
            "Check partner timestamp precision."
        )

    con.register("latest", latest)
    result = con.execute("""
        SELECT r.published_at,
               s.ticker,
               s.sentiment_score,
               r.source_type
        FROM scored s
        JOIN latest l
          ON s.article_id = l.article_id
         AND s.ticker     = l.ticker
         AND s.score_date = l.last_pass
        JOIN raw r
          ON r.article_id = s.article_id
         AND r.ticker     = s.ticker
    """).fetchdf()

    orphans = con.execute("""
        SELECT COUNT(*) FROM scored s
        LEFT JOIN raw r
          ON r.article_id = s.article_id
         AND r.ticker     = s.ticker
        WHERE r.article_id IS NULL
    """).fetchone()[0]
    if orphans:
        warnings.warn(
            f"load_news_for_panel: {orphans} scored rows have no raw "
            f"counterpart and were excluded",
            stacklevel=2,
        )

    result["published_at"] = pd.to_datetime(result["published_at"])
    return result

def pull_static_metadata(
    tickers: list[str] | None = None,
    *,
    fast: bool = True,
    force: bool = False,
) -> Path:
    """Build data/meta/tickers.parquet.

    fast=True (default): derive ticker + exchange from NASDAQ Trader
        FTP files. ~30 seconds. sector/industry/domicile/ipo_date are NA.
        Sufficient for compute_universe (needs exchange) and build_panel
        (sector/industry joined but not featurized).

    fast=False: per-ticker yfinance .info pull. ~1-3 hours for 5300
        tickers. Populates sector, industry, domicile, ipo_date.
    """
    if config.TICKERS_PATH.exists() and not force:
        return config.TICKERS_PATH

    if fast:
        df = _tickers_from_ftp()
    else:
        if tickers is None:
            tickers = fetch_candidate_tickers()
        df = _tickers_from_yfinance(tickers)

    df["as_of"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    df = df[[
        "ticker", "sector", "industry", "exchange",
        "domicile", "ipo_date", "as_of",
    ]]

    io.write_table(df, "tickers", path=config.TICKERS_PATH, force=force)
    return config.TICKERS_PATH


def _tickers_from_ftp() -> pd.DataFrame:
    """Build ticker -> exchange from NASDAQ Trader files. No yfinance."""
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

    nasdaq = pd.DataFrame({
        "ticker":   df_nasdaq.loc[nasdaq_mask, "Symbol"],
        "exchange": "N",
    })
    other = pd.DataFrame({
        "ticker":   df_other.loc[other_mask, "ACT Symbol"],
        "exchange": df_other.loc[other_mask, "Exchange"],
    })

    df = pd.concat([nasdaq, other], ignore_index=True)
    df = df.dropna(subset=["ticker"]).astype({"ticker": "string"})
    df["ticker"] = (df["ticker"]
                    .str.replace(".", "-", regex=False)
                    .str.replace("/", "-", regex=False))
    df = df[df["ticker"].str.len() > 0].drop_duplicates("ticker")

    for col in ("sector", "industry", "domicile"):
        df[col] = pd.NA
    df["ipo_date"] = pd.NaT

    return df.reset_index(drop=True)


def _tickers_from_yfinance(tickers: list[str]) -> pd.DataFrame:
    """Slow path: per-ticker .info pull. Not needed for the demo."""
    rows = []
    for i, t in enumerate(tickers, 1):
        try:
            info = yf.Ticker(t).info or {}
        except Exception:
            info = {}
        ipo = info.get("firstTradeDateMilliseconds")
        if ipo:
            ipo_date = pd.to_datetime(ipo, unit="ms", errors="coerce")
        else:
            ipo = info.get("firstTradeDateEpochUtc")
            ipo_date = pd.to_datetime(ipo, unit="s", errors="coerce") if ipo else pd.NaT
        rows.append({
            "ticker":   t,
            "sector":   info.get("sector"),
            "industry": info.get("industry"),
            "exchange": info.get("exchange"),
            "domicile": info.get("country"),
            "ipo_date": ipo_date,
        })
        if i % 200 == 0:
            print(f"  metadata: {i}/{len(tickers)}")
    return pd.DataFrame(rows)