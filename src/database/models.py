from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.utils.time import TimeUtils


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )
    last_login: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true"
    )
    theme_preference: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )
    role: Mapped[str] = mapped_column(String(20), default="user", server_default="user")
    avatar_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    top_genres: Mapped[str | None] = mapped_column(
        String(255), nullable=True
    )  # comma-separated

    ratings: Mapped[list[Rating]] = relationship(back_populates="user")
    watch_history: Mapped[list[WatchHistory]] = relationship(back_populates="user")
    watchlist: Mapped[list[Watchlist]] = relationship(back_populates="user")
    questionnaire_responses: Mapped[list[QuestionnaireResponse]] = relationship(
        back_populates="user"
    )


class Rating(Base):
    __tablename__ = "rating"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("user.id"), nullable=False, index=True
    )
    movie_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    rating_value: Mapped[float] = mapped_column(Float, nullable=False)
    genre_tag: Mapped[str | None] = mapped_column(String(50), nullable=True)
    review: Mapped[str | None] = mapped_column(Text, nullable=True)
    rated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )

    user: Mapped[User] = relationship(back_populates="ratings")


class WatchHistory(Base):
    __tablename__ = "watch_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("user.id"), nullable=False, index=True
    )
    movie_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    genre_tag: Mapped[str | None] = mapped_column(String(50), nullable=True)
    watched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )
    watch_duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)

    user: Mapped[User] = relationship(back_populates="watch_history")


class Watchlist(Base):
    __tablename__ = "watchlist"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("user.id"), nullable=False, index=True
    )
    movie_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )

    user: Mapped[User] = relationship(back_populates="watchlist")


class QuestionnaireResponse(Base):
    __tablename__ = "questionnaire_response"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("user.id"), nullable=False, index=True
    )
    question_id: Mapped[int] = mapped_column(Integer, nullable=False)
    answer_key: Mapped[str] = mapped_column(String(1), nullable=False)  # A, B, C, or D
    answered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )

    user: Mapped[User] = relationship(back_populates="questionnaire_responses")
