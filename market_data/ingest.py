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
    tickers: list[str],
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

def load_news_raw(
    *, path: Path | None = None
) -> pd.DataFrame:
    """Load and validate noisy_unscored across all delivery files.

    Cross-file uniqueness on (article_id, ticker) is enforced here,
    not in io.write_table. write_table only checks within a single
    file; the partner's immutability contract makes cross-file
    collisions "impossible", but overlapping adapter runs can
    violate that. If this raises, it is a data-quality bug upstream,
    not a bug in the loader.

    Empty directory returns an empty frame with the correct dtypes;
    callers (build_panel) must handle that path explicitly.
    """
    files = sorted((path or config.RAW_NEWS_RAW).glob("*.parquet"))
    if not files:
        return io.read_table("noisy_unscored")  # empty, schema-typed

    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)

    # Schema check (delegates to io's coerce, but catches missing cols early)
    expected = set(config.SCHEMAS["noisy_unscored"])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"noisy_unscored: missing columns {missing}")

    # Null and value-domain assertions
    if df["published_at"].isna().any():
        n = int(df["published_at"].isna().sum())
        raise ValueError(f"noisy_unscored: {n} null published_at")
    bad_src = ~df["source_type"].isin({"news", "social"})
    if bad_src.any():
        vals = df.loc[bad_src, "source_type"].unique().tolist()
        raise ValueError(f"noisy_unscored: invalid source_type {vals}")

    # Cross-file uniqueness — the whole point of loading all files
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
    are legal and expected. The latest pass is resolved by
    load_news_for_panel.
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

    Orphans (scored without raw) are counted and warned about but
    not raised — partner-side scoring of retracted articles is not
    our failure mode.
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

    # Latest scoring pass per (article_id, ticker)
    latest = con.execute("""
        SELECT article_id, ticker, MAX(score_date) AS last_pass
        FROM scored
        GROUP BY article_id, ticker
    """).fetchdf()

    # Sanity: latest must be unique per (article_id, ticker)
    if latest.duplicated(subset=["article_id", "ticker"]).any():
        raise ValueError(
            "load_news_for_panel: duplicate latest pass — "
            "score_date tie within the same second? "
            "Check partner's timestamp precision."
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

    # Orphan count: scored articles with no raw counterpart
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

def load_news_raw(
    *, path: Path | None = None
) -> pd.DataFrame:
    """Load and validate noisy_unscored across all delivery files.

    Cross-file uniqueness on (article_id, ticker) is enforced here,
    not in io.write_table. write_table only checks within a single
    file. If this raises, it is an upstream data-quality bug, not a
    loader bug.

    Empty directory returns an empty frame with the correct dtypes;
    callers must handle that path explicitly.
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