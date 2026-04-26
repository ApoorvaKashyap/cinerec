"""Dual-band ranking logic for recommendations.

This module applies a weighted scoring formula to search results,
using different weights for popular movies versus 'hidden gems' to
balance similarity, quality, and popularity.
"""

import polars as pl

from src.ml.config import (
    HIDDEN_GEM_WEIGHTS,
    POPULAR_THRESHOLD,
    STANDARD_WEIGHTS,
)


def rank(search_results: pl.DataFrame) -> pl.DataFrame:
    """Applies the dual-band ranking formula to cosine search results.

    Standard band (vote_count >= POPULAR_THRESHOLD):
        final_score = 0.65*similarity + 0.15*norm_bayesian_score
                    + 0.10*norm_vote_count + 0.05*norm_popularity
                    + 0.05*norm_recency

    Hidden gem band (vote_count < POPULAR_THRESHOLD):
        final_score = 0.80*similarity + 0.15*norm_bayesian_score
                    + 0.05*norm_vote_count

    Args:
        search_results: DataFrame from cosine_search(), containing similarity
                        and normalized signals.

    Returns:
        pl.DataFrame: DataFrame with `final_score` column added, sorted descending.
    """
    sw = STANDARD_WEIGHTS
    hw = HIDDEN_GEM_WEIGHTS

    standard_score = (
        sw["similarity"] * pl.col("similarity")
        + sw["bayesian_score"] * pl.col("norm_bayesian_score")
        + sw["vote_count"] * pl.col("norm_vote_count")
        + sw["popularity"] * pl.col("norm_popularity")
        + sw["recency"] * pl.col("norm_recency")
    )

    hidden_gem_score = (
        hw["similarity"] * pl.col("similarity")
        + hw["bayesian_score"] * pl.col("norm_bayesian_score")
        + hw["vote_count"] * pl.col("norm_vote_count")
    )

    return search_results.with_columns(
        pl.when(pl.col("vote_count") >= POPULAR_THRESHOLD)
        .then(standard_score)
        .otherwise(hidden_gem_score)
        .alias("final_score")
    ).sort("final_score", descending=True)
