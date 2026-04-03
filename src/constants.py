import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")


class THEMES(Enum):
    Light = 2
    Dark = 1
    System = 0


# Database URL — add DB_USER, DB_PASS, DB_HOST, DB_PORT, DB_NAME to your .env file
DATABASE_URL = (
    f"postgresql+psycopg://{os.getenv('DB_USER')}:{os.getenv('DB_PASS')}"
    f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

# JWT — add SECRET_KEY to your .env file
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60
REFRESH_TOKEN_EXPIRE_DAYS = 7

# Frontend URL — add FRONTEND_URL to your .env file
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")

# Parquet File Location
PARQUET_NAME = os.getenv("PARQUET_NAME", "movies")
PARQUET_DIR = Path(os.getenv("PARQUET_DIR", "data/"))
PARQUET_PATH = PARQUET_DIR / f"{PARQUET_NAME}.parquet"

# TMDB Image Base URL
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# Questionnaire
TOTAL_QUESTIONS = 10
VALID_KEYS = {"A", "B", "C", "D"}

# Avatar Settings
AVATAR_DIR = Path(os.getenv("AVATAR_DIR", "data/media/avatars"))
AVATAR_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_AVATAR_SIZE = 2 * 1024 * 1024  # 2MB
