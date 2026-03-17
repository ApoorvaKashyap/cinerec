import os
from pathlib import Path

import polars as pl
from fastapi import UploadFile
from loguru import logger

_DEFAULT_OUTPUT_PATH = str(Path(__file__).resolve().parent.parent.parent / "output")


async def convert_to_parquet(
    file: UploadFile, output_path: str = _DEFAULT_OUTPUT_PATH
) -> int:
    try:
        os.makedirs(output_path, exist_ok=True)
        df = pl.scan_csv(file.file)
        df.sink_parquet(
            os.path.join(output_path, f"{file.filename}.parquet".replace(".csv", ""))
        )
        logger.info(f"Converted {file.filename} to parquet")
        return 0
    except Exception as e:
        logger.error(f"Failed to convert {file.filename}: {e}")
        return 1
