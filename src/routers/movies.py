"""Movie catalog and search API router.

This module provides endpoints for fuzzy searching movies, retrieving
popular or top-rated movies by genre, and fetching individual movie details
from the Parquet catalog.
"""

import polars as pl
from fastapi import APIRouter, HTTPException, Query, status
from loguru import logger
from polars_fuzzy_match import fuzzy_match_score

from src.app.schemas import MovieCard, SearchInfo
from src.constants import TMDB_IMAGE_BASE
from src.database.movies import format_movie, get_all_genres, get_raw_lf

router = APIRouter(prefix="/movies", tags=["movies"])

_lf = get_raw_lf()
_genres = [g.title() for g in get_all_genres()]


@router.get("/search_data")
def prep_search_data() -> list[SearchInfo]:
    """Retrieves a base set of movies for client-side search autocomplete.

    Returns:
        list[SearchInfo]: A list of simplified movie records.
    """
    try:
        results: list[SearchInfo] = []
        res = (
            _lf.select(
                [
                    "id",
                    "title",
                    "genres",
                    "poster_path",
                    "release_date",
                    "vote_average",
                    "popularity",
                ]
            )
            .filter(pl.col("vote_average") >= 3.0)
            .limit(100000)
            .select(["id", "title", "genres", "poster_path", "release_date"])
            .collect(engine="streaming")
        )
        for m in res.iter_rows(named=True):
            results.append(
                SearchInfo(
                    movie_id=m["id"],
                    movie_title=m["title"],
                    genre_tag=[g.strip() for g in m["genres"].split(",")],
                    poster_url=f"{TMDB_IMAGE_BASE}/{m['poster_path']}",
                    date=m["release_date"],
                )
            )
        return results
    except Exception as e:
        logger.error(f"Error in prep_search_data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        ) from e


@router.get("/search")
async def search_movies(
    movie_name: str = Query(
        ..., min_length=3, description="The movie title to search for"
    ),
) -> list[MovieCard]:
    """Performs a fuzzy search against the movie catalog by title.

    Args:
        movie_name: The title string to search for.

    Returns:
        list[MovieCard]: Up to 10 matching movies sorted by match score.
    """
    global _lf
    try:
        # Perform the fuzzy search
        results = (
            _lf.with_columns(score=fuzzy_match_score(pl.col("title"), movie_name))
            .filter(pl.col("score").is_not_null())
            .sort("score", descending=True)
            .limit(10)
            .collect()
        )
        return [MovieCard(**format_movie(row)) for row in results.to_dicts()]
    except Exception as e:
        logger.error(f"Error scanning TMDB movies parquet: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        ) from e


@router.get("/genre-top/{genre}")
async def get_genre_top(genre: str) -> list[MovieCard]:
    """Retrieves the most popular movies for a specific genre.

    Args:
        genre: The genre name to filter by.

    Returns:
        list[MovieCard]: Up to 10 popular movies in the given genre.
    """
    global _lf
    try:
        results = (
            _lf.with_columns(pl.col("genres").str.split(",").alias("genres_list"))
            .explode("genres_list")
            .filter(pl.col("genres_list").str.contains(genre), ~pl.col("adult"))
            .sort("popularity", descending=True)
            .limit(10)
            .collect()
        )
        return [MovieCard(**format_movie(row)) for row in results.to_dicts()]
    except Exception as e:
        logger.error(f"Error getting genre top: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        ) from e


@router.get("/genres")
async def get_genres() -> list[str]:
    """Retrieves the list of all available genres.

    Returns:
        list[str]: A list of genre names.
    """
    global _lf, _genres
    try:
        return _genres
    except Exception as e:
        logger.error(f"Error getting genres: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        ) from e


@router.get("/popular")
async def get_popular() -> list[MovieCard]:
    """Retrieves the most popular movies overall.

    Returns:
        list[MovieCard]: Up to 10 popular movies.
    """
    global _lf
    try:
        results = (
            _lf.filter(~pl.col("adult"))
            .sort("popularity", descending=True)
            .limit(10)
            .collect()
        )
        return [MovieCard(**format_movie(row)) for row in results.to_dicts()]
    except Exception as e:
        logger.error(f"Error getting popular movies: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while fetching popular movies.",
        ) from e


@router.get("/")
def fetch_all() -> dict[str, list[MovieCard]]:
    """Retrieves top popular movies grouped by genre.

    Returns:
        dict[str, list[MovieCard]]: A mapping of genres to their top 20 movies.
    """
    global _lf
    try:
        base = (
            _lf.with_columns(pl.col("genres").str.split(",").alias("genres_list"))
            .explode("genres_list")
            .with_columns(pl.col("genres_list").str.strip_chars().alias("genre"))
            .filter(~pl.col("adult"))
        )
        ranked = (
            base.sort(["genre", "popularity"], descending=[False, True])
            .with_columns(
                pl.col("popularity")
                .rank(method="dense", descending=True)
                .over("genre")
                .alias("rank")
            )
            .filter(pl.col("rank") <= 20)
            .drop("rank")
            .collect()
        )

        result: dict[str, list[MovieCard]] = {}

        for (genre,), group in ranked.partition_by("genre", as_dict=True).items():
            if genre == "":
                genre = "Uncategorized"
            result[genre] = [MovieCard(**format_movie(row)) for row in group.to_dicts()]
            logger.info(f"Found {len(group)} movies for genre: {genre}")

        result = dict(
            sorted(result.items(), key=lambda x: (x[0] == "Uncategorized", x[0]))
        )
        return result

    except Exception as e:
        logger.error(f"Error getting genre top: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        ) from e


@router.get("/{movie_id}")
async def get_movie(movie_id: int) -> MovieCard:
    """Retrieves detailed information for a specific movie.

    Args:
        movie_id: The TMDB ID of the movie.

    Returns:
        MovieCard: The movie details.
    """
    global _lf
    try:
        result = _lf.filter(pl.col("id") == movie_id).limit(1).collect()

        if result.is_empty():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found"
            )

        movie_data = result.to_dicts()[0]
        return MovieCard(**format_movie(movie_data))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting movie {movie_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while fetching the movie.",
        ) from e
