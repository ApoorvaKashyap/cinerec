import polars as pl
from fastapi import APIRouter, Depends, HTTPException, Request, status
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select

from src.app.deps import get_current_user
from src.app.schemas import MovieCard
from src.database.connection import SessionDep
from src.database.models import User, Watchlist
from src.database.movies import get_lazy_frame, get_movies_by_ids
from src.ml.tasks.worker import update_user_confidence

router = APIRouter(prefix="/watchlist", tags=["watchlist"])


class WatchlistResponse(BaseModel):
    movie_id: int
    added_at: str


@router.get("/", response_model=list[MovieCard])
def get_watchlist(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> list[MovieCard]:
    watchlist_ids = (
        session.execute(
            select(Watchlist.movie_id)
            .where(Watchlist.user_id == current_user.id)
            .order_by(Watchlist.added_at.desc())
            .limit(50)
        )
        .scalars()
        .all()
    )

    if not watchlist_ids:
        return []

    movies = get_movies_by_ids(list(watchlist_ids))
    return [MovieCard(**m) for m in movies]


@router.post(
    "/{movie_id}", status_code=status.HTTP_201_CREATED, response_model=WatchlistResponse
)
def add_to_watchlist(
    movie_id: int,
    request: Request,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> WatchlistResponse:
    # Verify movie exists in catalog
    movie_row = (
        get_lazy_frame().filter(pl.col("id") == movie_id).select(["id"]).collect()
    )
    if movie_row.is_empty():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie {movie_id} not found in catalog",
        )

    # Check if already in watchlist
    existing = session.execute(
        select(Watchlist).where(
            Watchlist.user_id == current_user.id,
            Watchlist.movie_id == movie_id,
        )
    ).scalar_one_or_none()

    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Movie already in watchlist",
        )

    entry = Watchlist(user_id=current_user.id, movie_id=movie_id)
    session.add(entry)
    session.commit()
    session.refresh(entry)

    # Enqueue confidence signal
    queue = request.app.state.queue
    queue.enqueue(
        update_user_confidence,
        current_user.id,
        "watchlist_add",
        movie_id,
        False,  # watchlist add is not a positive signal for behaviour vector
    )

    logger.info(f"Watchlist add — user={current_user.id}, movie={movie_id}")
    return WatchlistResponse(
        movie_id=entry.movie_id,
        added_at=entry.added_at.isoformat(),
    )


@router.delete("/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_from_watchlist(
    movie_id: int,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> None:
    entry = session.execute(
        select(Watchlist).where(
            Watchlist.user_id == current_user.id,
            Watchlist.movie_id == movie_id,
        )
    ).scalar_one_or_none()

    if not entry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Movie not in watchlist",
        )

    session.delete(entry)
    session.commit()
    logger.info(f"Watchlist remove — user={current_user.id}, movie={movie_id}")


@router.get("/check/{movie_id}")
def check_watchlist(
    movie_id: int,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> dict:
    added: bool = bool(
        session.execute(
            select(Watchlist).where(
                Watchlist.user_id == current_user.id,
                Watchlist.movie_id == movie_id,
            )
        ).scalar_one_or_none()
        is not None
    )
    return {"added": added}
