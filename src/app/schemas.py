from pydantic import BaseModel, EmailStr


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
    answers: dict[int, str]  # {question_id: answer_key} e.g. {1: "A", 2: "C"}


class QuestionnaireStatusResponse(BaseModel):
    completed: bool
    answered_count: int
    total: int


class QuestionnaireAnswersResponse(BaseModel):
    answers: dict[int, str]  # {question_id: answer_key}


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
