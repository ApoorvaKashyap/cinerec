import os

import polars as pl
from fastapi import UploadFile
from loguru import logger

from src.constants import TMDB_PARQUET


async def convert_to_parquet(
    file: UploadFile,
    output_path: str = str(TMDB_PARQUET.absolute()),
) -> int:
    try:
        os.makedirs(output_path, exist_ok=True)
        df = pl.scan_csv(file.file)
        df.sink_parquet(os.path.join(output_path))
        logger.info(f"Converted {TMDB_PARQUET} to parquet")
        return 0
    except Exception as e:
        logger.error(f"Failed to convert {TMDB_PARQUET}: {e}")
        return 1
