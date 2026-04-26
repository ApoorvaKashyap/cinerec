"""Global constants and configuration for the application.

This module defines environment-specific variables, database connections,
JWT secrets, file paths, and application-wide settings.
"""

import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")


class THEMES(Enum):
    """Enumeration of available application themes."""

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

# Data File Locations
PARQUET_DIR = Path(os.getenv("PARQUET_PATH", "data/"))
TMDB_PARQUET = PARQUET_DIR / "tmdb.parquet"


STATIC_PATH = Path(os.getenv("STATIC_PATH", "static/data/"))
QUESTIONNAIRE_PATH = STATIC_PATH / "questionnaire.json"

# TMDB Image Base URL
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# Questionnaire
TOTAL_QUESTIONS = 10
VALID_KEYS = {"A", "B", "C", "D"}

# Redis
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

# Avatar Settings
AVATAR_DIR = Path(os.getenv("AVATAR_DIR", "data/media/avatars"))
AVATAR_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_AVATAR_SIZE = 2 * 1024 * 1024  # 2MB
