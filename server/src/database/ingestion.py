import os

import polars as pl
from loguru import logger


def convert_to_parquet(file_path: str, output_path: str = "server/output/") -> None:
    try:
        with open(file_path) as f:
            df = pl.scan_csv(f)
            df.sink_parquet(
                os.path.join(output_path, os.path.basename(file_path) + ".parquet")
            )
            logger.info(f"Converted {file_path} to parquet")
    except Exception as e:
        logger.error(f"Failed to convert {file_path}: {e}")


if __name__ == "__main__":
    convert_to_parquet(
        "server/input/TMDB_movie_dataset_v11.csv", "server/output/ml-32m/"
    )
