"""Filters and cleans the raw movie catalog.

This module processes the raw TMDB dataset, applying thresholds for
votes, runtime, and release year, and deduplicates the entries.
"""

import polars as pl
from loguru import logger

from src.constants import TMDB_PARQUET
from src.ml.config import (
    MAX_RUNTIME,
    MIN_RELEASE_YEAR,
    MIN_RUNTIME,
    MIN_VOTE_AVERAGE,
    MIN_VOTE_COUNT,
    MOVIES_FILTERED_PATH,
)


def filter_catalog() -> int:
    """Reads raw TMDB Parquet, filters, deduplicates, and saves the output.

    Returns:
        int: The number of movies remaining in the filtered catalog.
    """
    raw_path = TMDB_PARQUET
    filtered_path = MOVIES_FILTERED_PATH

    logger.info(f"Filtering catalog from {raw_path} to {filtered_path}")
    df = pl.scan_parquet(raw_path)
    total = df.select(pl.len()).collect().item()
    logger.info(f"Raw Catalog size: {total:,}")

    # Parse release_year from release_date
    df = df.with_columns(
        pl.col("release_date")
        .str.to_date(format="%Y-%m-%d", strict=False)
        .dt.year()
        .alias("release_year")
    )

    # Filter Catalog
    df = df.filter(
        (pl.col("vote_count") >= MIN_VOTE_COUNT)
        & (pl.col("vote_average") >= MIN_VOTE_AVERAGE)
        & (pl.col("runtime") >= MIN_RUNTIME)
        & (pl.col("runtime") <= MAX_RUNTIME)
        & (pl.col("status") == "Released")
        & (~pl.col("adult"))
        & (pl.col("overview").is_not_null() & (pl.col("overview") != ""))
        & (pl.col("genres").is_not_null() & (pl.col("genres") != ""))
        & (pl.col("release_year") >= MIN_RELEASE_YEAR)
        & (pl.col("release_year") <= pl.lit(__import__("datetime").date.today().year))
    )

    after_filter = df.select(pl.len()).collect().item()
    logger.info(f"After filtering: {after_filter:,} (dropped {total - after_filter:,})")

    # Deduplicate on (title, release_year) — keep entry with highest vote_count
    df = df.sort("vote_count", descending=True).unique(
        subset=["title", "release_year"], keep="first"
    )

    after_dedup = df.select(pl.len()).collect().item()
    logger.info(
        f"After deduplication: {after_dedup:,} "
        f"(dropped {after_filter - after_dedup:,} duplicates)"
    )

    df.sink_parquet(MOVIES_FILTERED_PATH)
    logger.info(f"Filtered catalog written to {MOVIES_FILTERED_PATH}")

    return after_dedup
