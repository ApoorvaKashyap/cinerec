import polars as pl
from loguru import logger

from src.ml.config import BAYESIAN_MIN_VOTES, MOVIES_FILTERED_PATH


def _normalize(col: str) -> pl.Expr:
    c = pl.col(col)
    return (c - c.min()) / (c.max() - c.min())


def compute_scores() -> None:
    """
    Compute Bayesian score and normalized ranking signals for each movie.
    Overwrites movies_filtered.parquet with the new columns added.

    New columns:
        bayesian_score          — IMDB-style quality score
        norm_bayesian_score     — bayesian_score normalized to [0, 1]
        norm_vote_count         — vote_count normalized to [0, 1]
        norm_popularity         — popularity normalized to [0, 1]
        norm_recency            — release_year normalized to [0, 1]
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
