import polars as pl
from fastapi import APIRouter, HTTPException, Query, status
from loguru import logger
from polars_fuzzy_match import fuzzy_match_score

from src.app.schemas import MovieCard
from src.database.movies import format_movie, get_raw_lf

router = APIRouter(prefix="/movies", tags=["movies"])

_lf = get_raw_lf()


@router.get("/search")
async def search_movies(
    movie_name: str = Query(
        ..., min_length=3, description="The movie title to search for"
    ),
) -> list[MovieCard]:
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
    global _lf
    try:
        results = (
            _lf.with_columns(pl.col("genres").str.split(",").alias("genres_list"))
            .explode("genres_list")
            .filter(pl.col("genres_list").str.contains(genre))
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
    global _lf
    try:
        results = (
            _lf.select(
                pl.col("genres")
                .str.split(",")
                .explode()
                .str.strip_chars()
                .drop_nulls()
                .alias("genre")
            )
            .unique()
            .sort("genre")
            .collect()
        )
        return results["genre"].to_list()
    except Exception as e:
        logger.error(f"Error getting genres: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        ) from e


@router.get("/popular")
async def get_popular() -> list[MovieCard]:
    global _lf
    try:
        results = _lf.sort("popularity", descending=True).limit(10).collect()
        return [MovieCard(**format_movie(row)) for row in results.to_dicts()]
    except Exception as e:
        logger.error(f"Error getting popular movies: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while fetching popular movies.",
        ) from e


@router.get("/{movie_id}")
async def get_movie(movie_id: int) -> MovieCard:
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
