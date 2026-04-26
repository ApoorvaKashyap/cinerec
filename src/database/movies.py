"""Movie data access functions.

This module provides utility functions for reading and querying the
filtered movies Parquet dataset using Polars.
"""

from pathlib import Path

import polars as pl

from src.constants import TMDB_IMAGE_BASE, TMDB_PARQUET
from src.ml.config import MOVIES_FILTERED_PATH


def get_lazy_frame() -> pl.LazyFrame:
    """Gets a Polars LazyFrame of the filtered movies dataset.

    Returns:
        pl.LazyFrame: A lazy frame of the filtered movies Parquet file.

    Raises:
        FileNotFoundError: If the filtered Parquet file does not exist.
    """
    if not MOVIES_FILTERED_PATH.exists():
        raise FileNotFoundError(
            f"Filtered movies Parquet not found at {MOVIES_FILTERED_PATH}. "
            "Run the pipeline first via POST /data/v1/pipeline/rebuild."
        )
    return pl.scan_parquet(MOVIES_FILTERED_PATH)


def get_raw_lf() -> pl.LazyFrame:
    """Gets a Polars LazyFrame of the raw TMDB movies dataset.

    Returns:
        pl.LazyFrame: A lazy frame of the raw TMDB Parquet file.

    Raises:
        FileNotFoundError: If the raw Parquet file does not exist.
    """
    if not Path(f"{TMDB_PARQUET}").exists():
        raise FileNotFoundError(
            f"Filtered movies Parquet not found at {TMDB_PARQUET}. "
            "Run the ingestion pipeline first via POST /data/v1/ingestion."
        )
    return pl.scan_parquet(TMDB_PARQUET)


def format_movie(row: dict) -> dict:
    """Formats a raw dictionary row into a standardized movie object.

    Args:
        row: A dictionary representing a single movie row.

    Returns:
        dict: The formatted movie dictionary with full image URLs.
    """
    poster = row.get("poster_path")
    backdrop = row.get("backdrop_path")
    return {
        "id": row.get("id"),
        "title": row.get("title"),
        "vote_average": row.get("vote_average"),
        "vote_count": row.get("vote_count"),
        "release_date": row.get("release_date"),
        "runtime": row.get("runtime"),
        "overview": row.get("overview"),
        "tagline": row.get("tagline"),
        "genres": row.get("genres"),
        "poster_url": f"{TMDB_IMAGE_BASE}{poster}" if poster else None,
        "backdrop_url": f"{TMDB_IMAGE_BASE}{backdrop}" if backdrop else None,
        "original_language": row.get("original_language"),
        "popularity": row.get("popularity"),
        "imdb_id": row.get("imdb_id"),
    }


MOVIE_COLUMNS = [
    "id",
    "title",
    "vote_average",
    "vote_count",
    "release_date",
    "runtime",
    "overview",
    "tagline",
    "genres",
    "poster_path",
    "backdrop_path",
    "original_language",
    "popularity",
    "imdb_id",
]


def get_movies_by_ids(movie_ids: list[int]) -> list[dict]:
    """Retrieves movies by a list of their IDs, maintaining the input order.

    Args:
        movie_ids: A list of movie IDs to fetch.

    Returns:
        list[dict]: A list of formatted movie dictionaries.
    """
    rows = (
        get_lazy_frame()
        .filter(pl.col("id").is_in(movie_ids))
        .select(MOVIE_COLUMNS)
        .collect()
        .to_dicts()
    )
    # Preserve recommendation order
    id_order = {mid: i for i, mid in enumerate(movie_ids)}
    rows.sort(key=lambda r: id_order.get(r["id"], 9999))
    return [format_movie(row) for row in rows]


def get_top_rated(limit: int = 10) -> list[dict]:
    """Retrieves the highest-rated movies with a minimum vote count.

    Args:
        limit: The maximum number of movies to return. Defaults to 10.

    Returns:
        list[dict]: A list of top-rated formatted movie dictionaries.
    """
    rows = (
        get_lazy_frame()
        .filter(pl.col("vote_count") > 1000)
        .select(MOVIE_COLUMNS)
        .sort("vote_average", descending=True)
        .limit(limit)
        .collect()
        .to_dicts()
    )
    return [format_movie(row) for row in rows]


def search_movies(query: str, limit: int = 20) -> list[dict]:
    """Searches for movies by title.

    Args:
        query: The search string to match against movie titles.
        limit: The maximum number of movies to return. Defaults to 20.

    Returns:
        list[dict]: A list of matching formatted movie dictionaries.
    """
    rows = (
        get_lazy_frame()
        .filter(pl.col("title").str.to_lowercase().str.contains(query.lower()))
        .select(MOVIE_COLUMNS)
        .sort("popularity", descending=True)
        .limit(limit)
        .collect()
        .to_dicts()
    )
    return [format_movie(row) for row in rows]


def get_movies_by_genre(genre: str, limit: int = 20) -> list[dict]:
    """Retrieves popular movies filtered by genre.

    Args:
        genre: The genre name to filter by.
        limit: The maximum number of movies to return. Defaults to 20.

    Returns:
        list[dict]: A list of matching formatted movie dictionaries.
    """
    rows = (
        get_lazy_frame()
        .filter(pl.col("genres").str.to_lowercase().str.contains(genre.lower()))
        .select(MOVIE_COLUMNS)
        .sort("popularity", descending=True)
        .limit(limit)
        .collect()
        .to_dicts()
    )
    return [format_movie(r) for r in rows]


def get_all_genres() -> list[str]:
    """Retrieves a unique, sorted list of all movie genres available.

    Returns:
        list[str]: A list of unique genre strings.
    """
    if not TMDB_PARQUET.exists():
        return []

    rows = (
        get_lazy_frame()
        .select("genres")
        .filter(pl.col("genres").is_not_null())
        .collect()
        .to_series()
        .to_list()
    )

    genres: set[str] = set()
    for genre_str in rows:
        if genre_str:
            for g in genre_str.split(","):
                genres.add(g.strip().lower())
    return sorted(genres)
