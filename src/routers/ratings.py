"""Movie rating API router.

This module provides endpoints for users to submit, retrieve, and delete
explicit movie ratings. Submitting a rating enqueues an asynchronous
update to the user's ML confidence score.
"""

import polars as pl
from fastapi import APIRouter, Depends, HTTPException, Request, status
from loguru import logger
from sqlalchemy import select

from src.app.deps import get_current_user
from src.app.schemas import RatingResponse, RatingSubmitRequest
from src.database.connection import SessionDep
from src.database.models import Rating, User
from src.database.movies import get_lazy_frame
from src.ml.tasks.worker import update_user_confidence

router = APIRouter(prefix="/ratings", tags=["ratings"])


@router.post("/", status_code=status.HTTP_201_CREATED, response_model=RatingResponse)
async def submit_rating(
    request: Request,
    session: SessionDep,
    body: RatingSubmitRequest,
    user: User = Depends(get_current_user),  # noqa: B008
) -> RatingResponse:
    """Submits a new rating or updates an existing one for a movie.

    Enqueues an asynchronous background job to update the user's
    ML behaviour confidence based on the rating.

    Args:
        request: The FastAPI request object (for accessing RQ queue).
        session: The SQLAlchemy database session.
        body: The rating payload.
        user: The authenticated user.

    Returns:
        RatingResponse: The saved rating record.
    """
    movie_row = (
        get_lazy_frame()
        .filter(pl.col("id") == body.movie_id)
        .select(["id", "genres"])
        .collect()
    )
    if movie_row.is_empty():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie {body.movie_id} not found",
        )

    genres_str = movie_row["genres"][0]
    genre_tag = genres_str.split(",")[0].strip() if genres_str else None

    existing = session.execute(
        select(Rating).where(
            Rating.user_id == user.id,
            Rating.movie_id == body.movie_id,
        )
    ).scalar_one_or_none()

    if existing:
        existing.rating_value = body.rating_value
        existing.review = body.review
        existing.genre_tag = genre_tag
        rating = existing
    else:
        rating = Rating(
            user_id=user.id,
            movie_id=body.movie_id,
            rating_value=body.rating_value,
            genre_tag=genre_tag,
            review=body.review,
        )
        session.add(rating)
    session.commit()
    session.refresh(rating)

    # Enqueue confidence update asynchronously
    # Rating >= 4.0 on a 0.5-5.0 scale is considered positive
    is_positive = body.rating_value >= 4.0
    queue = request.app.state.queue
    queue.enqueue(
        update_user_confidence,
        user.id,
        "explicit_rating",
        body.movie_id,
        is_positive,
    )

    logger.info(
        f"Rating submitted — user={user.id}, "
        f"movie={body.movie_id}, value={body.rating_value}"
    )
    return RatingResponse(
        id=rating.id,
        movie_id=rating.movie_id,
        rating_value=rating.rating_value,
        genre_tag=rating.genre_tag,
        review=rating.review,
    )


@router.delete("/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rating(
    movie_id: int,
    request: Request,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa : B008
) -> None:
    """Deletes a user's rating for a specific movie.

    Args:
        movie_id: The ID of the movie rating to delete.
        request: The FastAPI request object.
        session: The SQLAlchemy database session.
        current_user: The authenticated user.
    """
    rating = session.execute(
        select(Rating).where(
            Rating.user_id == current_user.id,
            Rating.movie_id == movie_id,
        )
    ).scalar_one_or_none()

    if not rating:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Rating not found",
        )

    session.delete(rating)
    session.commit()
    logger.info(f"Rating deleted — user={current_user.id}, movie={movie_id}")


@router.get("/", response_model=list[RatingResponse])
def get_user_ratings(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> list[RatingResponse]:
    """Retrieves all ratings submitted by the user.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        list[RatingResponse]: A list of the user's ratings ordered by date.
    """
    ratings = (
        session.execute(
            select(Rating)
            .where(Rating.user_id == current_user.id)
            .order_by(Rating.rated_at.desc())
        )
        .scalars()
        .all()
    )

    return [
        RatingResponse(
            id=r.id,
            movie_id=r.movie_id,
            rating_value=r.rating_value,
            genre_tag=r.genre_tag,
            review=r.review,
        )
        for r in ratings
    ]
