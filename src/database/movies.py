import polars as pl

from src.constants import PARQUET_PATH, TMDB_IMAGE_BASE


def get_lazy_frame() -> pl.LazyFrame:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Movies parquet not found at {PARQUET_PATH}. "
            "Upload a CSV via the admin endpoint first."
        )
    return pl.scan_parquet(PARQUET_PATH)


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


def get_movies_by_ids(movie_ids: list[int]) -> list[dict]:
    rows = (
        get_lazy_frame()
        .filter(pl.col("id").is_in(movie_ids))
        .select(
            [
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
        )
        .collect()
        .to_dicts()
    )
    id_order = {mid: i for i, mid in enumerate(movie_ids)}
    rows.sort(key=lambda r: id_order.get(r["id"], 9999))
    return [format_movie(row) for row in rows]


def get_top_rated(limit: int = 10) -> list[dict]:
    rows = (
        get_lazy_frame()
        .filter(pl.col("vote_count") > 1000)
        .select(
            [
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
        )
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
        .select(
            [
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
        )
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
        .select(
            [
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
        )
        .sort("popularity", descending=True)
        .limit(limit)
        .collect()
        .to_dicts()
    )
    return [format_movie(r) for r in rows]


def get_all_genres() -> list[str]:
    if not PARQUET_PATH.exists():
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
                genres.add(g.strip())
    return sorted(genres)
