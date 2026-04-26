"""SQLAlchemy ORM models for the database.

This module defines the database schema, including users, ratings,
watch history, watchlists, questionnaire responses, and ML state tables.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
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
    ml_state: Mapped[UserMLState | None] = relationship(
        back_populates="user", uselist=False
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
    watch_completion_pct: Mapped[float | None] = mapped_column(Float, nullable=True)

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
    preference_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_vector: Mapped[list[float]] = mapped_column(
        JSONB, nullable=False
    )  # 384-dim sentence-transformer embedding stored as JSONB array of floats
    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", index=True
    )

    user: Mapped[User] = relationship(back_populates="questionnaire_responses")
    answers: Mapped[list[QuestionnaireAnswer]] = relationship(
        back_populates="response", cascade="all, delete-orphan"
    )
    retakes_as_previous: Mapped[list[QuestionnaireRetake]] = relationship(
        back_populates="previous_response",
        foreign_keys="QuestionnaireRetake.previous_response_id",
    )
    retakes_as_new: Mapped[list[QuestionnaireRetake]] = relationship(
        back_populates="new_response",
        foreign_keys="QuestionnaireRetake.new_response_id",
    )


class QuestionnaireAnswer(Base):
    __tablename__ = "questionnaire_answer"
    __table_args__ = (
        UniqueConstraint(
            "response_id", "question_id", name="uq_answer_response_question"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    response_id: Mapped[int] = mapped_column(
        ForeignKey("questionnaire_response.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[int] = mapped_column(Integer, nullable=False)
    # Multi-select: stores all chosen option keys e.g. ['A', 'C']
    answer_keys: Mapped[list[str]] = mapped_column(ARRAY(String(1)), nullable=False)

    response: Mapped[QuestionnaireResponse] = relationship(back_populates="answers")


class QuestionnaireRetake(Base):
    __tablename__ = "questionnaire_retake"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("user.id"), nullable=False, index=True
    )
    previous_response_id: Mapped[int] = mapped_column(
        ForeignKey("questionnaire_response.id"), nullable=False
    )
    new_response_id: Mapped[int] = mapped_column(
        ForeignKey("questionnaire_response.id"), nullable=False
    )
    confidence_before: Mapped[float] = mapped_column(Float, nullable=False)
    # confidence_after = confidence_before * 0.75
    confidence_after: Mapped[float] = mapped_column(Float, nullable=False)
    retaken_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
    )

    previous_response: Mapped[QuestionnaireResponse] = relationship(
        back_populates="retakes_as_previous",
        foreign_keys=[previous_response_id],
    )
    new_response: Mapped[QuestionnaireResponse] = relationship(
        back_populates="retakes_as_new",
        foreign_keys=[new_response_id],
    )


class UserMLState(Base):
    __tablename__ = "user_ml_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("user.id"), unique=True, nullable=False, index=True
    )
    last_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=TimeUtils.get_current_time,
        server_default="now()",
        onupdate=TimeUtils.get_current_time,
    )

    # confidence = 1 - exp(-0.1 * weighted_signal_count)
    # Signal weights: explicit rating=1.0, watched>80%=0.8, watched 40-80%=0.3,
    # watchlist add=0.2
    # On questionnaire retake: confidence *= 0.75
    behaviour_confidence: Mapped[float] = mapped_column(
        Float, default=0.0, server_default="0.0", nullable=False
    )
    weighted_signal_count: Mapped[float] = mapped_column(
        Float, default=0.0, server_default="0.0", nullable=False
    )
    # Counts only positive signals (is_positive=True) — used as n in the
    # behaviour vector running average, kept separate from weighted_signal_count
    # which drives confidence and includes non-positive signals
    positive_signal_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    # 384-dim behaviour-derived user vector. NULL until first liked interaction.
    behaviour_vector: Mapped[list[float] | None] = mapped_column(JSONB, nullable=True)

    user: Mapped[User] = relationship(back_populates="ml_state")
