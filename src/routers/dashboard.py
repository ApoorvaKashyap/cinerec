from fastapi import APIRouter, Depends
from loguru import logger
from sqlalchemy import func, select

from src.app.deps import get_current_user
from src.app.schemas import DashboardStats, GenreStat, MovieCard
from src.database.connection import SessionDep
from src.database.models import Rating, User, WatchHistory, Watchlist
from src.database.movies import get_movies_by_ids, get_top_rated
from src.utils.time import TimeUtils

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/recommendations", response_model=list[MovieCard])
async def get_recommendations(
    session: SessionDep,
    current_user: User = Depends(get_current_user),
) -> list[MovieCard]:
    rated_ids = (
        session.execute(
            select(Rating.movie_id).where(Rating.user_id == current_user.id)
        )
        .scalars()
        .all()
    )
    movies = get_top_rated(limit=30)
    unseen = [m for m in movies if m["id"] not in rated_ids][:10]
    logger.info(f"Recommendations fetched for current_user {current_user.id}")
    return [MovieCard(**m) for m in unseen]


@router.get("/watchlist", response_model=list[MovieCard])
async def get_watchlist(
    session: SessionDep,
    current_user: User = Depends(get_current_user),
) -> list[MovieCard]:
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
    logger.info(
        f"Watchlist fetched for current_user {current_user.id}: {len(movies)} movies"
    )
    return [MovieCard(**m) for m in movies]


@router.get("/recently-rated", response_model=list[MovieCard])
async def get_recently_rated(
    session: SessionDep,
    current_user: User = Depends(get_current_user),
) -> list[MovieCard]:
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
    logger.info(
        f"Recently rated fetched for current_user {current_user.id}: {len(movies)} movies"
    )
    return [MovieCard(**m) for m in movies]


@router.get("/stats", response_model=DashboardStats)
async def get_stats(
    session: SessionDep,
    current_user: User = Depends(get_current_user),
) -> DashboardStats:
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

    logger.info(f"Stats fetched for current_user {current_user.id}")

    return DashboardStats(
        movies_watched_this_month=movies_this_month,
        total_watch_time_minutes=total_seconds // 60,
        average_rating_given=round(avg_rating, 1) if avg_rating else None,
        favourite_genre=favourite_genre,
        genre_breakdown=genre_breakdown,
    )
