from pathlib import Path

import polars as pl

from src.constants import TMDB_IMAGE_BASE, TMDB_PARQUET
from src.ml.config import MOVIES_FILTERED_PATH


def get_lazy_frame() -> pl.LazyFrame:
    if not MOVIES_FILTERED_PATH.exists():
        raise FileNotFoundError(
            f"Filtered movies Parquet not found at {MOVIES_FILTERED_PATH}. "
            "Run the pipeline first via POST /data/v1/pipeline/rebuild."
        )
    return pl.scan_parquet(MOVIES_FILTERED_PATH)


def get_raw_lf() -> pl.LazyFrame:
    if not Path(f"{TMDB_PARQUET}").exists():
        raise FileNotFoundError(
            f"Filtered movies Parquet not found at {TMDB_PARQUET}. "
            "Run the ingestion pipeline first via POST /data/v1/ingestion."
        )
    return pl.scan_parquet(TMDB_PARQUET)


def format_movie(row: dict) -> dict:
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
