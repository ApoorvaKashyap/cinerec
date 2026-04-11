from pathlib import Path

import polars as pl
from loguru import logger

from src.ml.config import EMBEDDINGS_PATH, MOVIELENS_MIN_RATINGS


def load_movielens(movielens_dir: str | Path) -> pl.DataFrame:
    """
    Load MovieLens ratings, map to TMDB IDs, and filter to movies
    present in the embedding catalog.

    Expects the following files in movielens_dir:
        ratings.csv — userId, movieId, rating, timestamp
        links.csv   — movieId, imdbId, tmdbId

    Args:
        movielens_dir: path to the directory containing MovieLens CSV files

    Returns:
        Polars DataFrame with columns [user_id, tmdb_id, rating] containing
        only catalog movies and users with >= MOVIELENS_MIN_RATINGS ratings.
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
