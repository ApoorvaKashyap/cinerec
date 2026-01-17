from datetime import datetime

from pydantic import EmailStr
from sqlmodel import Field, SQLModel

from src.constants import THEMES
from src.utils.time import TimeUtils


class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    email: EmailStr = Field(index=True, unique=True)
    name: str
    password_hash: str
    created_at: datetime = Field(default=TimeUtils.get_current_time())
    last_login: datetime | None = None
    is_active: bool = Field(default=True)
    theme_preference: int = Field(default=THEMES.System)
