from collections.abc import Generator
from typing import Annotated

from fastapi import Depends
from sqlmodel import Session, create_engine

from src.constants import DATABASE_URL

# connect_args = {"check_same_thread": False} # For SQLite, not needed for PostgreSQL

engine = create_engine(DATABASE_URL)


def create_db_and_tables() -> None:
    from src.database.models import SQLModel

    print("Creating database tables...")
    SQLModel.metadata.create_all(engine)


def get_session() -> Generator[Session]:
    with Session(engine) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
