"""Pydantic schemas for data validation and serialization.

This module contains the Pydantic models used to define and validate
the shapes of incoming requests and outgoing responses across the API.
"""

from enum import Enum

from pydantic import BaseModel, EmailStr, Field


class SignUpRequest(BaseModel):
    email: EmailStr
    password: str
    name: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    refresh_token: str
    user: dict


class MovieCard(BaseModel):
    id: int
    title: str
    vote_average: float | None
    vote_count: int | None
    release_date: str | None
    runtime: int | None
    overview: str | None
    tagline: str | None
    genres: str | None  # comma-separated string
    poster_url: str | None
    backdrop_url: str | None
    original_language: str | None
    popularity: float | None
    imdb_id: str | None


class GenreStat(BaseModel):
    genre: str
    count: int


class DashboardStats(BaseModel):
    movies_watched_this_month: int
    total_watch_time_minutes: int
    average_rating_given: float | None
    favourite_genre: str | None
    genre_breakdown: list[GenreStat]


class DashboardResponse(BaseModel):
    recommendations: list[MovieCard]
    watchlist: list[MovieCard]
    recently_rated: list[MovieCard]
    stats: DashboardStats


class QuestionnaireSubmitRequest(BaseModel):
    answers: dict[int, list[str]]  # {question_id: [selected_keys]} e.g. {1: ["A", "C"]}


class QuestionnaireStatusResponse(BaseModel):
    completed: bool
    answered_count: int
    total: int


class QuestionnaireAnswersResponse(BaseModel):
    answers: dict[int, list[str]]  # {question_id: [selected_keys]}


class RatingSubmitRequest(BaseModel):
    movie_id: int
    rating_value: float = Field(..., ge=0.5, le=5.0)
    review: str | None = None


class RatingResponse(BaseModel):
    id: int
    movie_id: int
    rating_value: float
    genre_tag: str | None
    review: str | None


class WatchCompletion(Enum):
    completed = "completed"  # watched the whole thing   → watch_high (>=80%)
    left_midway = "left_midway"  # watched most of it        → watch_mid (40-80%)
    just_the_beginning = "just_the_beginning"  # watched part of it → watch_low (<40%)


# Maps self-reported completion to signal type and approximate pct
COMPLETION_MAP: dict[WatchCompletion, tuple[str, float]] = {
    WatchCompletion.completed: ("watch_high", 1.0),
    WatchCompletion.left_midway: ("watch_mid", 0.6),
    WatchCompletion.just_the_beginning: ("watch_low", 0.2),
}


class WatchEventRequest(BaseModel):
    movie_id: int
    completion: WatchCompletion


class WatchEventResponse(BaseModel):
    id: int
    movie_id: int
    watch_completion_pct: float | None
    genre_tag: str | None
    # answers: dict[int, str]  # {question_id: answer_key}


class UserProfile(BaseModel):
    id: int
    name: str
    email: str
    role: str
    theme_preference: int
    avatar_url: str | None
    top_genres: list[str]
    created_at: str


class UpdateProfileRequest(BaseModel):
    name: str


class UpdatePreferencesRequest(BaseModel):
    theme_preference: int
    top_genres: list[str]  # max 3 genres


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


class DeleteAccountRequest(BaseModel):
    password: str  # require password confirmation


class SearchInfo(BaseModel):
    movie_id: int
    movie_title: str | None
    genre_tag: list[str] | None
    poster_url: str | None
    date: str | None
