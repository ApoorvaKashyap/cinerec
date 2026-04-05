import polars as pl
from fastapi import APIRouter, Depends, HTTPException, Request, status
from loguru import logger
from sqlalchemy import select

from src.app.deps import get_current_user
from src.app.schemas import COMPLETION_MAP, WatchEventRequest, WatchEventResponse
from src.database.connection import SessionDep
from src.database.models import User, WatchHistory
from src.database.movies import get_lazy_frame
from src.ml.tasks.worker import update_user_confidence

router = APIRouter(prefix="/history", tags=["watch-history"])


@router.post(
    "/", status_code=status.HTTP_201_CREATED, response_model=WatchEventResponse
)
def record_watch_event(
    body: WatchEventRequest,
    request: Request,
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> WatchEventResponse:
    movie_row = (
        get_lazy_frame()
        .filter(pl.col("id") == body.movie_id)
        .select(["id", "genres"])
        .collect()
    )

    if movie_row.is_empty():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Movie {body.movie_id} not found in catalog",
        )

    genres_str = movie_row["genres"][0]
    genres_tag = genres_str.split(",").strip() if genres_str else None

    signal_type, completion_pct = COMPLETION_MAP[body.completion]

    event = WatchHistory(
        user_id=current_user.id,
        movie_id=body.movie_id,
        watch_completion_pct=completion_pct,
        genre_tag=genres_tag,
    )

    session.add(event)
    session.commit()
    session.refresh(event)

    # Only enqueue confidence update for meaningful signals
    if signal_type != "watch_low":
        is_positive = signal_type == "watch_high"
        queue = request.app.state.queue
        queue.enqueue(
            update_user_confidence,
            current_user.id,
            signal_type,
            body.movie_id,
            is_positive,
        )

    logger.info(
        f"Watch event recorded — user={current_user.id}, "
        f"movie={body.movie_id}, completion={body.completion}"
    )
    return WatchEventResponse(
        id=event.id,
        movie_id=event.movie_id,
        watch_completion_pct=event.watch_completion_pct,
        genre_tag=event.genre_tag,
    )


@router.get("/", response_model=list[WatchEventResponse])
def get_watch_history(
    session: SessionDep,
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> list[WatchEventResponse]:
    events = (
        session.execute(
            select(WatchHistory)
            .where(WatchHistory.user_id == current_user.id)
            .order_by(WatchHistory.watched_at.desc())
            .limit(50)
        )
        .scalars()
        .all()
    )

    return [
        WatchEventResponse(
            id=e.id,
            movie_id=e.movie_id,
            watch_completion_pct=e.watch_completion_pct,
            genre_tag=e.genre_tag,
        )
        for e in events
    ]
