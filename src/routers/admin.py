"""Admin API router for analytics and catalog statistics.

This module provides endpoints for generating user signup metrics,
churn profiles, genre distribution, and movie catalog details, primarily
for use in the admin dashboard.
"""

import logging
from collections import Counter
from datetime import datetime, timedelta

import polars as pl
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import Date, case, cast, func, select
from sqlalchemy.exc import SQLAlchemyError

from src.app.deps import require_admin
from src.database.connection import SessionDep
from src.database.models import Rating, User
from src.database.movies import get_raw_lf
from src.ml.config import MOVIES_FILTERED_PATH

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


# ── Helpers ────────────────────────────────────────────────────────────────────


def _db_error(endpoint: str, exc: Exception) -> HTTPException:
    """Log and convert a DB exception into a 503 HTTP error."""
    logger.exception("Admin endpoint %s failed: %s", endpoint, exc)
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"Database error in {endpoint}. Please try again later.",
    )


def _parquet_available() -> bool:
    """Return True only when the filtered parquet file exists and is non-empty."""
    try:
        return MOVIES_FILTERED_PATH.exists() and MOVIES_FILTERED_PATH.stat().st_size > 0
    except OSError:
        return False


def _scan_filtered() -> pl.LazyFrame:
    """Scan the filtered parquet, raising 503 if unavailable."""
    if not _parquet_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Filtered movie catalog is not yet available. Run the pipeline first.",
        )
    return pl.scan_parquet(MOVIES_FILTERED_PATH)


# ── User Analytics ─────────────────────────────────────────────────────────────


@router.get("/user-signup")
def get_user_signup(
    session: SessionDep,
    user: User = Depends(require_admin),  # noqa: B008
) -> list[dict]:
    """Retrieves daily user signup counts.

    Returns a chronological list of dates and the number of users who signed up.

    Args:
        session: The SQLAlchemy database session.
        user: The authenticated admin user.

    Returns:
        list[dict]: A list of dictionaries containing 'date' and 'count'.
    """
    try:
        results = (
            session.query(
                cast(User.created_at, Date).label("date"),
                func.count(User.id).label("count"),
            )
            .group_by(cast(User.created_at, Date))
            .order_by("date")
            .all()
        )
        return [{"date": str(r.date), "count": r.count} for r in results]
    except SQLAlchemyError as exc:
        raise _db_error("/user-signup", exc) from exc


@router.get("/monthly-growth")
def get_monthly_growth(
    session: SessionDep,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict:
    """Calculates monthly signup counts and recent growth rate.

    Returns signup counts bucketed by month (YYYY-MM) along with the
    percentage change from the previous month.

    Args:
        session: The SQLAlchemy database session.
        user: The authenticated admin user.

    Returns:
        dict: A dictionary containing 'monthly' counts, 'new_users' in the
              current month, and the 'growth_rate'.
    """
    try:
        month_trunc = func.date_trunc("month", User.created_at)
        rows = (
            session.query(
                month_trunc.label("month"), func.count(User.id).label("count")
            )
            .group_by(month_trunc)
            .order_by(month_trunc)
            .all()
        )
    except SQLAlchemyError as exc:
        raise _db_error("/monthly-growth", exc) from exc

    if not rows:
        return {}

    monthly: dict[str, int] = {r.month.strftime("%Y-%m"): r.count for r in rows}

    # Calculate month-over-month growth rate for the most recent two months
    counts = list(monthly.values())
    if len(counts) >= 2 and counts[-2] > 0:
        growth_rate = round((counts[-1] - counts[-2]) / counts[-2] * 100, 2)
    else:
        growth_rate = None

    return {
        "monthly": monthly,
        "new_users": counts[-1] if counts else 0,
        "growth_rate": growth_rate,
    }


@router.get("/churn-profile")
def get_churn_risk_profile(
    session: SessionDep,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict:
    """Buckets users by churn risk based on their last login.

    Categories:
        - Active: Logged in within the last 7 days.
        - Slipping: Logged in between 8 and 30 days ago.
        - Churned: Logged in more than 30 days ago.
        - Never Logged In: Null last login.

    Args:
        session: The SQLAlchemy database session.
        user: The authenticated admin user.

    Returns:
        dict: Counts of users in each risk category.
    """
    try:
        now = datetime.utcnow()

        # Users with a known last_login
        risk_rows = (
            session.query(
                case(
                    (User.last_login >= now - timedelta(days=7), "Active"),
                    (User.last_login >= now - timedelta(days=30), "Slipping"),
                    else_="Churned",
                ).label("risk_level"),
                func.count(User.id).label("count"),
            )
            .filter(User.last_login.isnot(None))
            .group_by("risk_level")
            .all()
        )

        # Users who never logged in
        never_logged_in = (
            session.query(func.count(User.id))
            .filter(User.last_login.is_(None))
            .scalar()
        ) or 0

        result = {row.risk_level: row.count for row in risk_rows}
        result["Never Logged In"] = never_logged_in
        return result

    except SQLAlchemyError as exc:
        raise _db_error("/churn-profile", exc) from exc


@router.get("/average-lifespan")
def get_average_lifespan(
    session: SessionDep,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict:
    """Calculates the average duration between account creation and last login.

    Args:
        session: The SQLAlchemy database session.
        user: The authenticated admin user.

    Returns:
        dict: A dictionary containing 'average_lifespan_days' and the
              number of 'users_included'.
    """
    try:
        avg_span = (
            session.query(func.avg(User.last_login - User.created_at))
            .filter(User.last_login.isnot(None))
            .scalar()
        )
        total_with_login = (
            session.query(func.count(User.id))
            .filter(User.last_login.isnot(None))
            .scalar()
        ) or 0

        # avg_span is a timedelta on PostgreSQL; extract total days safely
        avg_days: float | None = None
        if avg_span is not None:
            if hasattr(avg_span, "total_seconds"):
                avg_days = round(avg_span.total_seconds() / 86400, 1)
            else:
                # Fallback for dialects that return a raw number of seconds/days
                try:
                    avg_days = round(float(avg_span), 1)
                except TypeError, ValueError:
                    avg_days = None

        return {
            "average_lifespan_days": avg_days,
            "users_included": total_with_login,
        }

    except SQLAlchemyError as exc:
        raise _db_error("/average-lifespan", exc) from exc


# ── Genre Analytics ────────────────────────────────────────────────────────────


@router.get("/genre-distribution")
def get_genre_distribution(
    session: SessionDep,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict:
    """Retrieves the most rated genres across all users.

    Args:
        session: The SQLAlchemy database session.
        user: The authenticated admin user.

    Returns:
        dict: A mapping of genre names to their total rating counts.
    """
    try:
        rows = session.execute(
            select(Rating.genre_tag, func.count(Rating.id).label("count"))
            .where(Rating.genre_tag.isnot(None))
            .where(Rating.genre_tag != "")
            .group_by(Rating.genre_tag)
            .order_by(func.count(Rating.id).desc())
        ).all()
        return {row.genre_tag: row.count for row in rows}
    except SQLAlchemyError as exc:
        raise _db_error("/genre-distribution", exc) from exc


@router.get("/top-rated-genres")
def get_top_rated_genres(
    session: SessionDep,
    user: User = Depends(require_admin),  # noqa: B008
) -> dict:
    """Calculates the average rating per genre (minimum 10 ratings).

    Args:
        session: The SQLAlchemy database session.
        user: The authenticated admin user.

    Returns:
        dict: A mapping of genre names to their average rating and count.
    """
    try:
        rows = session.execute(
            select(
                Rating.genre_tag,
                func.avg(Rating.rating_value).label("avg_rating"),
                func.count(Rating.id).label("count"),
            )
            .where(Rating.genre_tag.isnot(None))
            .where(Rating.genre_tag != "")
            .group_by(Rating.genre_tag)
            .having(func.count(Rating.id) >= 10)
            .order_by(func.avg(Rating.rating_value).desc())
        ).all()
        return {
            row.genre_tag: {
                "avg_rating": round(float(row.avg_rating), 2),
                "count": row.count,
            }
            for row in rows
        }
    except SQLAlchemyError as exc:
        raise _db_error("/top-rated-genres", exc) from exc


# ── Movie Catalog Analytics ────────────────────────────────────────────────────


@router.get("/movie-details")
def get_movie_details(
    user: User = Depends(require_admin),  # noqa: B008
) -> dict:
    """Retrieves aggregate statistics about the movie catalog.

    Includes raw vs filtered sizes, genre and decade breakdowns,
    top movies by popularity, and hidden gems. Returns degraded metrics
    if the filtered catalog is missing.

    Args:
        user: The authenticated admin user.

    Returns:
        dict: Catalog metrics and lists of top movies.
    """
    try:
        raw_lf = get_raw_lf()
        total: int = raw_lf.select(pl.len()).collect().item()
        released: int = (
            raw_lf.filter(pl.col("status") == "Released")
            .select(pl.len())
            .collect()
            .item()
        )
        with_overview: int = (
            raw_lf.filter(
                pl.col("status") == "Released",
                pl.col("overview").is_not_null(),
                pl.col("overview") != "",
            )
            .select(pl.len())
            .collect()
            .item()
        )
    except Exception as exc:
        logger.exception("Failed to read raw movie catalog: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Raw movie catalog is unavailable.",
        ) from exc

    # Filtered catalog — all sections degrade gracefully if parquet is missing
    viable = 0
    genre_counts: dict[str, int] = {}
    decade_counts: dict[str, int] = {}
    top_movies: list[dict] = []
    hidden_gems: list[dict] = []

    if _parquet_available():
        try:
            lf = pl.scan_parquet(MOVIES_FILTERED_PATH)
            viable = lf.select(pl.len()).collect().item()

            # Genre breakdown
            genres_series = lf.select("genres").collect()["genres"].drop_nulls()
            counter: Counter = Counter()
            for genres_str in genres_series.to_list():
                if not genres_str:
                    continue
                for g in genres_str.split(","):
                    g = g.strip()
                    if g:
                        counter[g] += 1
            genre_counts = dict(counter.most_common(20))

            # Decade breakdown
            decade_rows = (
                lf.with_columns(((pl.col("release_year") // 10) * 10).alias("decade"))
                .group_by("decade")
                .agg(pl.len().alias("count"))
                .sort("decade")
                .collect()
                .to_dicts()
            )
            decade_counts = {
                f"{r['decade']}s": r["count"]
                for r in decade_rows
                if r.get("decade") is not None
            }

            # Top 10 by vote count
            top_movies = (
                lf.select(
                    [
                        "id",
                        "title",
                        "vote_average",
                        "vote_count",
                        "genres",
                        "release_year",
                    ]
                )
                .sort("vote_count", descending=True)
                .limit(10)
                .collect()
                .to_dicts()
            )

            # Hidden gems — bayesian_score column may not always exist
            gem_cols = lf.columns if hasattr(lf, "columns") else []
            required_gem_cols = {
                "id",
                "title",
                "vote_average",
                "vote_count",
                "genres",
                "release_year",
                "bayesian_score",
            }
            collected_schema = lf.collect_schema()
            if all(c in collected_schema for c in required_gem_cols):
                hidden_gems = (
                    lf.filter(
                        pl.col("vote_count").is_between(100, 999),
                    )
                    .select(list(required_gem_cols))
                    .sort("bayesian_score", descending=True)
                    .limit(10)
                    .collect()
                    .to_dicts()
                )

        except Exception as exc:
            # Log but don't fail the whole endpoint — return what we have
            logger.exception("Error reading filtered catalog sections: %s", exc)

    return {
        "catalog": {
            "total_raw": total,
            "released": released,
            "with_overview": with_overview,
            "viable_filtered": viable,
            "filter_retention_pct": round(viable / total * 100, 2) if total else 0,
        },
        "genre_breakdown": genre_counts,
        "decade_breakdown": decade_counts,
        "top_movies_by_popularity": top_movies,
        "top_hidden_gems": hidden_gems,
    }
