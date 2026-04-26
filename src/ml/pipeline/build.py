"""Orchestrates the machine learning data pipeline.

This module provides the main entry point to run the sequence of
filtering, text generation, scoring, and embedding tasks.
"""

import time

from loguru import logger

from src.ml.pipeline.embed import generate_embeddings
from src.ml.pipeline.filter import filter_catalog
from src.ml.pipeline.score import compute_scores
from src.ml.pipeline.text import generate_profile_texts


def build_pipeline() -> dict[str, float | int]:
    """Runs the full ML pipeline in sequence.

    The sequence includes:
        1. Filter and deduplicate raw TMDB Parquet.
        2. Generate structured profile texts.
        3. Compute Bayesian scores and normalized signals.
        4. Generate sentence-transformer embeddings.

    Returns:
        dict[str, float | int]: A summary dict with catalog size and build duration.
    """
    logger.info("Starting pipeline build")
    start = time.perf_counter()

    step_start = time.perf_counter()
    catalog_size = filter_catalog()
    logger.info(f"Step 1 complete — filter ({time.perf_counter() - step_start:.1f}s)")

    step_start = time.perf_counter()
    generate_profile_texts()
    logger.info(f"Step 2 complete — text ({time.perf_counter() - step_start:.1f}s)")

    step_start = time.perf_counter()
    compute_scores()
    logger.info(f"Step 3 complete — score ({time.perf_counter() - step_start:.1f}s)")

    step_start = time.perf_counter()
    generate_embeddings()
    logger.info(f"Step 4 complete — embed ({time.perf_counter() - step_start:.1f}s)")

    total = time.perf_counter() - start
    logger.info(f"Pipeline build complete in {total:.1f}s — {catalog_size:,} movies")

    return {"catalog_size": catalog_size, "build_duration_seconds": round(total, 1)}
