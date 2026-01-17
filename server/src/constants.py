import os
from enum import Enum

from dotenv import load_dotenv

load_dotenv(".env")


class THEMES(Enum):
    Light = 2
    Dark = 1
    System = 0


DATABASE_URL = f"postgresql+psycopg://{os.getenv('DB_USER')}:{os.getenv('DB_PASS')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
