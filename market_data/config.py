from __future__ import annotations
import json
from pathlib import Path


### Paths
ROOT            = Path(__file__).resolve().parent.parent
DATA            = ROOT / "data"
RAW_PRICES      = DATA / "raw" / "prices"
RAW_NEWS_RAW    = DATA / "raw" / "news_raw"
RAW_NEWS_SCORED = DATA / "raw" / "news_scored"
META            = DATA / "meta"
PANEL           = DATA / "panel"
TARGETS_DIR     = DATA / "targets"

SPLITS_PATH      = META / "splits.json"
TICKERS_PATH     = META / "tickers.parquet"
UNIVERSE_PATH    = META / "universe.parquet"
CONCORDANCE_PATH = META / "concordance.csv"
NEXT_DAY_PATH    = TARGETS_DIR / "next_day.parquet"

ALL_DIRS = (RAW_PRICES, RAW_NEWS_RAW, RAW_NEWS_SCORED, META, PANEL, TARGETS_DIR)

def ensure_dirs() -> None:
    """Create all data directories"""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)

### Time
TIMEZONE      = "UTC"
HISTORY_START = "2016-01-01"
HISTORY_END   = "2026-12-31"

SPLITS = {
    "train": ("2016-01-04", "2020-12-31"),
    "val":   ("2021-01-04", "2022-12-30"),
    "test":  ("2023-01-03", "2026-12-31"),
}

# drop last PURGE_DAYS of each split
PURGE_DAYS = 5

TZ_MARKET = "America/New_York"

SESSION_TIMES = {
    "regular_open":  (9, 30),
    "regular_close": (16, 0),
}

# "prev_close_to_close" previous day close to current day close
# "calendar_day" just the same date
SENTIMENT_BUCKET = "prev_close_to_close"

### Universe
UNIVERSE = {
    "min_price_usd":           5.0,
    "min_dollar_vol_60d_usd":  1_000_000.0,
    "min_history_days":        60,
    "top_n":                   1000,
    # N = NYSE, A = NYSE American, P = NYSE Arca, Z = Cboe BZX, V = IEX.
    "allowed_exchanges": {"N", "A", "P", "Z", "V"},
    "exclude_name_patterns": [
        "warrant", "preferred", "depositary", "units", "contingent value",
    ],
}


### wtf is a par que t (data storage)
PARQUET_COMPRESSION = "snappy"
PANEL_PARTITION_BY  = "year"

IMMUTABLE_TABLES = frozenset({
    "prices_raw",
    "noisy_unscored",
    "cleaned_scored",
    "tickers",
})



SCHEMAS: dict[str, dict[str, str]] = {

    # Raw yfinance pull; one parquet per 'as_of' in data/raw/prices/
    "prices_raw": {
        "date":      "datetime64[ns]",
        "ticker":    "string",
        "open_adj":  "float64",
        "high_adj":  "float64",
        "low_adj":   "float64",
        "close_adj": "float64",
        "volume":    "float64",
        "as_of":     "datetime64[ns]",
    },

    # Static metadata, pulled once, frozen
    "tickers": {
        "ticker":   "string",
        "sector":   "string",
        "industry": "string",
        "exchange": "string",
        "domicile": "string",
        "ipo_date": "datetime64[ns]",
        "as_of":    "datetime64[ns]",
    },

    # Daily tradeability
    "universe": {
        "date":              "datetime64[ns]",
        "ticker":            "string",
        "is_tradeable":      "bool",
        "rank_by_liquidity": "Int64",
        "as_of":             "datetime64[ns]",
    },

    "noisy_unscored": {
        "article_id":   "string", # hash of (url, published_at)
        "published_at": "datetime64[ns]", # UTC full timestamp
        "ticker":       "string",
        "source_type":  "string", # news, social
        "source":       "string",
        "headline":     "string",
        "raw_text":     "string",
        "url":          "string",
        "scrape_date":  "datetime64[ns]", # UTC full timestamp
    },

    "cleaned_scored": {
        "article_id":              "string",
        "ticker":                  "string",
        "sentiment_score":         "float64", # [-1, 1]
        "sentiment_model_version": "string",
        "score_date":              "datetime64[ns]",  # UTC full timestamp
    },
    # Final long panel, partitioned by year
    "panel": {
        "date":                   "datetime64[ns]",
        "ticker":                 "string",
        "open_adj":               "float64",
        "high_adj":               "float64",
        "low_adj":                "float64",
        "close_adj":              "float64",
        "volume":                 "float64",
        "ret_1d_log":             "Float64",
        "vol_20d":                "Float64",
        "dollar_vol_60d_median":  "Float64",
        "is_tradeable":           "bool",
        "sector":                 "string",
        "industry":               "string",
        "sent_mean_news":         "Float64",
        "sent_mean_social":       "Float64",
        "sent_count_news":        "int64",
        "sent_count_social":      "int64",
        "sent_dispersion_news":   "Float64",
        "sent_dispersion_social": "Float64",
        "has_news":               "bool",
        "has_social":             "bool",
        "days_since_news":        "Int64",
        "days_since_social":      "Int64",
        "as_of":                  "datetime64[ns]",
    },

    # Targets keyed by (date, ticker)
    "targets": {
        "date":               "datetime64[ns]",
        "ticker":             "string",
        "ret_next_1d_simple": "Float64",
        "ret_next_1d_log":    "Float64",
        "ret_next_1d_rank":   "Float64",
        "ret_next_1d_excess": "Float64",
        "exists_next_day":    "bool",
        "as_of":              "datetime64[ns]",
    },
}

PRIMARY_TARGET = "ret_next_1d_log"


UNIQUE_KEYS = {
    "prices_raw":     ["date", "ticker", "as_of"],
    "noisy_unscored": ["article_id", "ticker"],
    "cleaned_scored": ["article_id", "ticker", "score_date"],
    "tickers":        ["ticker"],
    "universe":       ["date", "ticker"],
    "panel":          ["date", "ticker"],
    "targets":        ["date", "ticker"],
}

def write_splits(path: Path = SPLITS_PATH) -> None:
    """Check/Write splits file
    """
    ensure_dirs()
    payload = {
        "splits": {k: list(v) for k, v in SPLITS.items()},
        "purge_days": PURGE_DAYS,
    }
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != payload:
            raise RuntimeError(
                f"{path} exists but does not match config.SPLITS"
            )
        return
    path.write_text(json.dumps(payload, indent=2))
