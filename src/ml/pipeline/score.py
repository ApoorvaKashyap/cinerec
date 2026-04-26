"""Computes ranking scores and normalizes features.

This module calculates Bayesian IMDB-style scores for movies and
normalizes various features (votes, popularity, recency) to a [0, 1] scale.
"""

import polars as pl
from loguru import logger

from src.ml.config import BAYESIAN_MIN_VOTES, MOVIES_FILTERED_PATH


def _normalize(col: str) -> pl.Expr:
    """Creates a Polars expression to normalize a column to [0, 1].

    Args:
        col: The name of the column to normalize.

    Returns:
        pl.Expr: A Polars expression for min-max normalization.
    """
    c = pl.col(col)
    return (c - c.min()) / (c.max() - c.min())


def compute_scores() -> None:
    """Computes Bayesian score and normalized ranking signals.

    Overwrites movies_filtered.parquet with the new columns added, including
    bayesian_score, norm_bayesian_score, norm_vote_count, norm_popularity,
    and norm_recency.
    """
    logger.info("Computing Bayesian scores and normalized signals")

    m = BAYESIAN_MIN_VOTES

    # Compute catalog mean vote average (C) as a scalar
    C = (
        pl.scan_parquet(MOVIES_FILTERED_PATH)
        .select(pl.col("vote_average").mean())
        .collect()
        .item()
    )
    logger.info(f"Catalog mean vote average (C): {C:.4f}")

    (
        pl.scan_parquet(MOVIES_FILTERED_PATH)
        .with_columns(
            (
                (pl.col("vote_count") / (pl.col("vote_count") + m))
                * pl.col("vote_average")
                + (m / (pl.col("vote_count") + m)) * C
            ).alias("bayesian_score")
        )
        .with_columns(
            _normalize("bayesian_score").alias("norm_bayesian_score"),
            _normalize("vote_count").alias("norm_vote_count"),
            _normalize("popularity").alias("norm_popularity"),
            _normalize("release_year").alias("norm_recency"),
        )
        .sink_parquet(MOVIES_FILTERED_PATH)
    )

    logger.info("Scores written to filtered catalog")
