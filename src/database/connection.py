from collections.abc import Generator
from typing import Annotated

from fastapi import Depends
from loguru import logger
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from src.constants import DATABASE_URL
from src.database.models import Base

engine = create_engine(DATABASE_URL)


def create_db_and_tables() -> None:
    inspector = inspect(engine)
    logger.info("Creating database tables...")
    for table in Base.metadata.tables.values():
        if not inspector.has_table(table.name):
            table.create(engine)


def get_session() -> Generator[Session]:
    with Session(engine) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
