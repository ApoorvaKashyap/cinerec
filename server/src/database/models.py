from datetime import datetime

from sqlmodel import Field, SQLModel

from src.constants import THEMES


class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True)
    name: str
    password_hash: str
    created_at: datetime = Field(default=datetime.now())
    last_login: datetime | None = None
    is_active: bool = Field(default=True)
    theme_preference: int = Field(default=THEMES.System)
