"""User dashboard API router.

This module provides endpoints for user-specific recommendations,
recent watchlist items, recently rated movies, and aggregate dashboard
statistics like total watch time and favourite genres.
"""

from fastapi import APIRouter, Depends
from loguru import logger
from sqlalchemy import func, select

from src.app.deps import get_current_user
from src.app.schemas import DashboardStats, GenreStat, MovieCard
from src.database.connection import SessionDep
from src.database.models import (
    QuestionnaireResponse,
    Rating,
    User,
    UserMLState,
    WatchHistory,
    Watchlist,
)
from src.database.movies import get_movies_by_ids, get_top_rated
from src.ml.config import EMBEDDINGS_PATH
from src.ml.engine.recommend import get_recommendations
from src.utils.time import TimeUtils

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def get_dashboard_recommendations(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> list[MovieCard]:
    """Generates personalized movie recommendations for the user's dashboard.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        list[MovieCard]: A list of up to 20 recommended movies.
    """
    # Get active questionnaire response
    active_response = session.execute(
        select(QuestionnaireResponse).where(
            QuestionnaireResponse.user_id == current_user.id,
            QuestionnaireResponse.is_active == True,  # noqa: E712
        )
    ).scalar_one_or_none()

    # Fall back to top rated if no questionnaire response
    if active_response is None or not EMBEDDINGS_PATH.exists():
        logger.info(
            f"No questionnaire or embeddings for user {current_user.id} "
            "— using top rated"
        )
        movies = get_top_rated(limit=10)
        return [MovieCard(**m) for m in movies]

    # Get ML state for hybrid blending
    ml_state = session.execute(
        select(UserMLState).where(UserMLState.user_id == current_user.id)
    ).scalar_one_or_none()

    behaviour_vector = ml_state.behaviour_vector if ml_state else None
    behaviour_confidence = ml_state.behaviour_confidence if ml_state else 0.0

    # Exclude already rated and watchlisted movies
    rated_ids = (
        session.execute(
            select(Rating.movie_id).where(Rating.user_id == current_user.id)
        )
        .scalars()
        .all()
    )

    watchlist_ids = (
        session.execute(
            select(Watchlist.movie_id).where(Watchlist.user_id == current_user.id)
        )
        .scalars()
        .all()
    )

    exclude_ids = list(set(rated_ids) | set(watchlist_ids))

    movie_ids = get_recommendations(
        questionnaire_vector=active_response.embedding_vector,
        behaviour_vector=behaviour_vector,
        behaviour_confidence=behaviour_confidence,
        k=20,
        exclude_movie_ids=exclude_ids,
    )

    movies = get_movies_by_ids(movie_ids)
    logger.info(
        f"ML recommendations fetched for user {current_user.id}: {len(movies)} movies "
        f"(confidence={behaviour_confidence:.2f})"
    )
    return [MovieCard(**m) for m in movies]


def get_watchlist(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> list[MovieCard]:
    """Retrieves the user's most recently added watchlist items.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        list[MovieCard]: Up to 20 recent watchlist movies.
    """
    watchlist_ids = (
        session.execute(
            select(Watchlist.movie_id)
            .where(Watchlist.user_id == current_user.id)
            .order_by(Watchlist.added_at.desc())
            .limit(20)
        )
        .scalars()
        .all()
    )

    if not watchlist_ids:
        return []

    movies = get_movies_by_ids(list(watchlist_ids))
    logger.info(f"Watchlist fetched for user {current_user.id}: {len(movies)} movies")
    return [MovieCard(**m) for m in movies]


def get_recently_rated(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> list[MovieCard]:
    """Retrieves the user's most recently rated movies.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        list[MovieCard]: Up to 20 recently rated movies.
    """
    rated_ids = (
        session.execute(
            select(Rating.movie_id)
            .where(Rating.user_id == current_user.id)
            .order_by(Rating.rated_at.desc())
            .limit(20)
        )
        .scalars()
        .all()
    )

    if not rated_ids:
        return []

    movies = get_movies_by_ids(list(rated_ids))
    logger.info(
        f"Recently rated fetched for user {current_user.id}: {len(movies)} movies"
    )
    return [MovieCard(**m) for m in movies]


def get_stats(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> DashboardStats:
    """Calculates aggregate viewing statistics for the dashboard.

    Args:
        session: The SQLAlchemy database session.
        current_user: The authenticated user.

    Returns:
        DashboardStats: Statistics including movies watched this month,
                        total watch time, average rating, and genre breakdown.
    """
    now = TimeUtils.get_current_time()
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    movies_this_month = session.execute(
        select(func.count(WatchHistory.id))
        .where(WatchHistory.user_id == current_user.id)
        .where(WatchHistory.watched_at >= month_start)
    ).scalar_one()

    total_seconds = session.execute(
        select(func.coalesce(func.sum(WatchHistory.watch_duration_seconds), 0))
        .where(WatchHistory.user_id == current_user.id)
        .where(WatchHistory.watched_at >= month_start)
    ).scalar_one()

    avg_rating = session.execute(
        select(func.avg(Rating.rating_value)).where(Rating.user_id == current_user.id)
    ).scalar_one()

    genre_rows = session.execute(
        select(Rating.genre_tag, func.count(Rating.id).label("count"))
        .where(Rating.user_id == current_user.id)
        .where(Rating.genre_tag.isnot(None))
        .group_by(Rating.genre_tag)
        .order_by(func.count(Rating.id).desc())
        .limit(6)
    ).all()

    genre_breakdown = [
        GenreStat(genre=row.genre_tag, count=row.count) for row in genre_rows
    ]
    favourite_genre = genre_breakdown[0].genre if genre_breakdown else None

    logger.info(f"Stats fetched for user {current_user.id}")

    return DashboardStats(
        movies_watched_this_month=movies_this_month,
        total_watch_time_minutes=total_seconds // 60,
        average_rating_given=round(avg_rating, 1) if avg_rating else None,
        favourite_genre=favourite_genre,
        genre_breakdown=genre_breakdown,
    )
