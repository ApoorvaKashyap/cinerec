"""Data ingestion utilities for the application.

This module contains functions for handling the upload and conversion
of CSV data (such as TMDB datasets) into Parquet format for faster querying.
"""

import os

import dateutil.parser
import polars as pl
from fastapi import UploadFile
from loguru import logger

from src.constants import TMDB_PARQUET


async def convert_to_parquet(
    file: UploadFile,
    output_path: str = str(TMDB_PARQUET.absolute()),
) -> int:
    """Converts an uploaded CSV file to a Parquet file.

    Reads a CSV file containing movie data, filters out rows without
    an overview or with an invalid release date, sorts by popularity,
    and saves the result as a Parquet file.

    Args:
        file: The uploaded CSV file.
        output_path: The destination path for the Parquet file. Defaults to TMDB_PARQUET.

    Returns:
        int: 1 if successful, 0 if an error occurred.
    """
    try:
        await file.seek(0)
        parent_dir = os.path.dirname(output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        df = (
            pl.scan_csv(file.file)
            .filter(pl.col("overview").is_not_null() & (pl.col("overview") != ""))
            .filter(
                pl.col("release_date").str.to_date("%Y-%m-%d", strict=False)
                >= dateutil.parser.parse(
                    "1900-01-01"
                ).date()  # Changed to >= (likely what you want)
            )
            .sort(pl.col("popularity"), descending=True)
        )
        if os.path.exists(output_path):
            if os.path.isdir(output_path):
                os.rmdir(output_path)  # Remove the accidental directory from before
            else:
                os.remove(output_path)
        df.sink_parquet(os.path.join(output_path), engine="streaming")
        logger.info(f"Converted {TMDB_PARQUET} to parquet")
        return 1
    except Exception as e:
        logger.error(f"Failed to convert {TMDB_PARQUET}: {e}")
        return 0
