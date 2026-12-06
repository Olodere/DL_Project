from __future__ import annotations

import os
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from . import config


### Table-path mapping
SINGLE_FILE_TABLES: dict[str, Path] = {
    "tickers":  config.TICKERS_PATH,
    "universe": config.UNIVERSE_PATH,
}

MULTI_FILE_TABLES: dict[str, Path] = {
    "prices_raw":     config.RAW_PRICES,
    "noisy_unscored": config.RAW_NEWS_RAW,
    "cleaned_scored": config.RAW_NEWS_SCORED,
    "panel":          config.PANEL,
    "targets":        config.TARGETS_DIR,
}

### DuckDB
def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()

### Discovery
def _read_files(table: str) -> list[Path]:
    if table in SINGLE_FILE_TABLES:
        p = SINGLE_FILE_TABLES[table]
        return [p] if p.exists() else []
    if table in MULTI_FILE_TABLES:
        base = MULTI_FILE_TABLES[table]
        if not base.exists():
            return []
        flat = set(base.glob("*.parquet"))
        nested = set(base.glob("**/*.parquet"))
        return sorted(flat | nested)
    raise ValueError(f"unknown table: {table!r}")


def table_exists(table: str) -> bool:
    """At least one file for the table exists"""
    return bool(_read_files(table))


def describe(table: str) -> str:
    """Size summary of a table"""
    files = _read_files(table)
    if not files:
        return f"{table}: empty (no files)"
    total = sum(f.stat().st_size for f in files)
    return f"{table}: {len(files)} file(s), {total / 1024 ** 2:.1f} MB"

### Reading
def read_table(
    table: str,
    *,
    columns: list[str] | None = None,
    where: str | None = None,
    coerce: bool = True,
    path: Path | str | None = None,
) -> pd.DataFrame:
    """Read a table

    table : table name from config.SCHEMAS
    columns(optional) : columns to select
    where(optional) : SQL WHERE clause
    coerce(optional) : re-apply schema data types
    path(optional) : override the table's path

    Return pandas DataFrame
    """
    if table not in config.SCHEMAS:
        raise ValueError(f"unknown table: {table!r}")

    if path is not None:
        p = Path(path)
        files = sorted(p.glob("**/*.parquet")) if p.is_dir() else [p]
    else:
        files = _read_files(table)

    if not files:
        schema = config.SCHEMAS[table]
        cols = columns if columns else list(schema.keys())
        return pd.DataFrame({
            c: pd.Series([], dtype=schema[c]) for c in cols if c in schema
        })

    cols_sql = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    files_sql = "[" + ", ".join(
        "'" + str(f).replace("'", "''") + "'" for f in files
    ) + "]"
    sql = (
        f"SELECT {cols_sql} "
        f"FROM read_parquet({files_sql}, hive_partitioning=0)"
    )
    if where:
        sql += f" WHERE {where}"

    df = connect().execute(sql).fetchdf()

    if coerce:
        schema = config.SCHEMAS[table]
        extra = [c for c in df.columns if c not in schema]
        partition_extras = [c for c in extra if c in ("year", "month")]
        if partition_extras:
            df = df.drop(columns=partition_extras)
            extra = [c for c in extra if c not in partition_extras]
        if extra:
            raise ValueError(
                f"{table}: unexpected columns on read: {extra}"
            )
        df = _coerce_dtypes(df, {c: schema[c] for c in df.columns})

    return df

### Writing
def write_table(
    df: pd.DataFrame,
    table: str,
    *,
    path: Path | str | None = None,
    partition_by: str | None = None,
    force: bool = False,
) -> Path | list[Path]:
    """Write a DataFrame as a Parquet table

    df : dataframe
    table : table name
    path : explicit file path (single-file tables or per-event files).
           If None, the default is used for single-file tables. For
           partitioned writes, path is the base directory (default if None).
    partition_by : if set, write as Hive-partitioned files. Accepts a schema
           column name, or "year"/"month" derived from a "date" column.
    force : override the immutability guard for tables in
            config.IMMUTABLE_TABLES.
    """
    if table not in config.SCHEMAS:
        raise ValueError(f"unknown table: {table!r}")

    if partition_by is None and path is not None:
        p = Path(path)
        if p.suffix != ".parquet":
            raise ValueError(
                f"single-file path must end in .parquet: {p}"
            )

    df = _validate_and_coerce(df, table)
    _check_unique(df, table)

    is_immutable = table in config.IMMUTABLE_TABLES

    if partition_by is not None:
        return _write_partitioned(
            df, table, partition_by, is_immutable, force, base_dir=path
        )
    return _write_single(df, table, path, is_immutable, force)

### Helpers
def _validate_and_coerce(df: pd.DataFrame, table: str) -> pd.DataFrame:
    schema = config.SCHEMAS[table]
    df = df.copy()

    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns: {missing}")

    extra = [c for c in df.columns if c not in schema]
    if extra:
        raise ValueError(f"{table}: unexpected columns: {extra}")

    return _coerce_dtypes(df, schema)


def _coerce_dtypes(df: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
    for col, dtype in schema.items():
        if col not in df.columns:
            continue
        df[col] = _coerce_column(df[col], dtype)
    return df


def _coerce_column(s: pd.Series, dtype: str) -> pd.Series:
    if dtype.startswith("datetime64"):
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif not pd.api.types.is_datetime64_any_dtype(s):
            s = pd.to_datetime(s)
            if isinstance(s.dtype, pd.DatetimeTZDtype):
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    if str(s.dtype) != dtype:
        s = s.astype(dtype)
    return s


def _check_unique(df: pd.DataFrame, table: str) -> None:
    keys = config.UNIQUE_KEYS.get(table)
    if not keys:
        return
    dup_mask = df.duplicated(subset=keys, keep=False)
    if dup_mask.any():
        raise ValueError(
            f"{table}: {int(dup_mask.sum())} duplicate rows on {keys}"
        )


def _write_single(
    df: pd.DataFrame,
    table: str,
    path: Path | str | None,
    is_immutable: bool,
    force: bool,
) -> Path:
    if path is None:
        if table not in SINGLE_FILE_TABLES:
            raise ValueError(
                f"{table}: no default path; pass path= explicitly"
            )
        path = SINGLE_FILE_TABLES[table]
    path = Path(path)

    if is_immutable and path.exists() and not force:
        raise RuntimeError(
            f"{path} exists and {table!r} is immutable; "
            "pass force=True to override"
        )

    _atomic_write(df, path)
    return path


def _write_partitioned(
    df: pd.DataFrame,
    table: str,
    partition_by: str,
    is_immutable: bool,
    force: bool,
    base_dir: Path | str | None,
) -> list[Path]:
    part_series, part_name = _resolve_partition(df, table, partition_by)

    if base_dir is None:
        if table not in MULTI_FILE_TABLES:
            raise ValueError(
                f"{table}: no default directory for partitioned writes"
            )
        base_dir = MULTI_FILE_TABLES[table]
    base_dir = Path(base_dir)

    work = df.copy()
    work["__partition__"] = part_series.values

    written: list[Path] = []
    for value, group in work.groupby("__partition__"):
        part_df = group.drop(columns=["__partition__"])
        part_path = base_dir / f"{part_name}={value}" / "part-0.parquet"

        if is_immutable and part_path.exists() and not force:
            raise RuntimeError(
                f"{part_path} exists and {table!r} is immutable; "
                "pass force=True to override"
            )

        _atomic_write(part_df, part_path)
        written.append(part_path)

    return written


def _resolve_partition(
    df: pd.DataFrame, table: str, partition_by: str
) -> tuple[pd.Series, str]:
    schema = config.SCHEMAS[table]
    if partition_by in schema:
        return df[partition_by], partition_by
    if partition_by == "year":
        if "date" not in df.columns:
            raise ValueError("cannot derive 'year': no 'date' column")
        return df["date"].dt.year, "year"
    if partition_by == "month":
        if "date" not in df.columns:
            raise ValueError("cannot derive 'month': no 'date' column")
        return df["date"].dt.strftime("%Y-%m"), "month"
    raise ValueError(
        f"cannot resolve partition_by={partition_by!r} for table {table!r}"
    )


def _atomic_write(df: pd.DataFrame, target: Path) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_str = tempfile.mkstemp(suffix=".parquet", dir=str(target.parent))
    os.close(fd)
    tmp = Path(tmp_str)

    try:
        df.to_parquet(
            tmp, compression=config.PARQUET_COMPRESSION, index=False
        )
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
