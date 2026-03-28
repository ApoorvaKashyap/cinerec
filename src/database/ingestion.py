import os

import polars as pl
from fastapi import UploadFile
from loguru import logger

from src.constants import PARQUET_NAME, PARQUET_PATH


async def convert_to_parquet(
    file: UploadFile,
    output_path: str = str(PARQUET_PATH.absolute()),
) -> int:
    try:
        os.makedirs(output_path, exist_ok=True)
        df = pl.scan_csv(file.file)
        df.sink_parquet(
            os.path.join(output_path, f"{PARQUET_NAME}.parquet".replace(".csv", ""))
        )
        logger.info(f"Converted {PARQUET_NAME} to parquet")
        return 0
    except Exception as e:
        logger.error(f"Failed to convert {PARQUET_NAME}: {e}")
        return 1
