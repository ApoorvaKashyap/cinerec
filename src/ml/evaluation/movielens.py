"""MovieLens dataset loader for evaluation.

This module reads MovieLens ratings and links, maps the IDs to TMDB,
and filters the dataset to match the current embedding catalog.
"""

from pathlib import Path

import polars as pl
from loguru import logger

from src.ml.config import EMBEDDINGS_PATH, MOVIELENS_MIN_RATINGS


def load_movielens(movielens_dir: str | Path) -> pl.DataFrame:
    """Loads and filters MovieLens ratings.

    Expects 'ratings.csv' and 'links.csv' in the given directory. It maps
    MovieLens IDs to TMDB IDs, drops missing links, and filters out movies
    not present in the embedding catalog, as well as users with fewer than
    the required minimum ratings.

    Args:
        movielens_dir: The path to the directory containing MovieLens CSV files.

    Returns:
        pl.DataFrame: A Polars DataFrame with columns [user_id, tmdb_id, rating].
    """
    movielens_dir = Path(movielens_dir)
    logger.info(f"Loading MovieLens ratings from {movielens_dir}")

    ratings = pl.scan_csv(movielens_dir / "ratings.csv").select(
        pl.col("userId").alias("user_id"),
        pl.col("movieId").alias("movie_id"),
        pl.col("rating"),
    )
    links = (
        pl.scan_csv(movielens_dir / "links.csv")
        .select(
            pl.col("movieId").alias("movie_id"),
            pl.col("tmdbId").alias("tmdb_id"),
        )
        .filter(pl.col("tmdb_id").is_not_null())
    )

    # Cast tmdb_id to int — links.csv stores it as float due to nulls
    links = links.with_columns(pl.col("tmdb_id").cast(pl.Int64))

    # Map MovieLens IDs to TMDB IDs
    mapped = ratings.join(links, on="movie_id", how="inner").drop("movie_id")

    # Filter to movies present in the embedding catalog
    catalog_ids = pl.scan_parquet(EMBEDDINGS_PATH).select(
        pl.col("movie_id").alias("tmdb_id")
    )
    mapped = mapped.join(catalog_ids, on="tmdb_id", how="inner")

    # Filter to users with at least MOVIELENS_MIN_RATINGS ratings
    user_counts = (
        mapped.group_by("user_id")
        .agg(pl.len().alias("n_ratings"))
        .filter(pl.col("n_ratings") >= MOVIELENS_MIN_RATINGS)
        .select("user_id")
    )
    mapped = mapped.join(user_counts, on="user_id", how="inner")

    result = mapped.collect()

    n_users = result["user_id"].n_unique()
    n_movies = result["tmdb_id"].n_unique()
    logger.info(
        f"MovieLens loaded — {len(result):,} ratings, "
        f"{n_users:,} users, {n_movies:,} catalog movies"
    )

    return result
