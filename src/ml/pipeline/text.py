"""Generates structured profile texts for movies.

This module creates a unified text representation of each movie by
combining its title, genres, release year, overview, and keywords.
These texts are used as input for the embedding model.
"""

import polars as pl
from loguru import logger

from src.ml.config import MOVIES_FILTERED_PATH


def _build_profile_text(
    title: str,
    genres: str,
    release_year: int | None,
    overview: str,
    keywords: str | None,
    tagline: str | None,
) -> str:
    """Constructs a unified profile string for a single movie.

    Args:
        title: The movie title.
        genres: A string of genres.
        release_year: The year the movie was released.
        overview: A brief summary of the movie's plot.
        keywords: A comma-separated string of keywords.
        tagline: The movie's tagline.

    Returns:
        str: The combined profile text.
    """
    year_str = f" released in {release_year}" if release_year else ""
    text = f"Title: {title}\n\n"
    text += f"This is a {genres} film{year_str}.\n\n"
    text += f"Plot: {overview.strip()}\n"

    if tagline and tagline.strip():
        text += f"\n{tagline.strip()}\n"

    if keywords and keywords.strip():
        # Deduplicate keywords while preserving order
        seen: set[str] = set()
        unique_keywords: list[str] = []
        for kw in keywords.split(","):
            kw = kw.strip()
            if kw and kw.lower() not in seen:
                seen.add(kw.lower())
                unique_keywords.append(kw)
        if unique_keywords:
            text += f"\nThemes include {', '.join(unique_keywords)}."

    return text.strip()


def generate_profile_texts() -> int:
    """Generates a profile_text column for each movie in the filtered catalog.

    Overwrites movies_filtered.parquet with the new column included.

    Returns:
        int: The number of movies processed.
    """
    logger.info("Generating profile texts")

    df = pl.scan_parquet(MOVIES_FILTERED_PATH)
    df = df.collect()

    profile_texts = [
        _build_profile_text(
            title=row["title"],
            genres=row["genres"],
            release_year=row["release_year"],
            overview=row["overview"],
            keywords=row.get("keywords"),
            tagline=row.get("tagline"),
        )
        for row in df.iter_rows(named=True)
    ]

    df = df.with_columns(pl.Series("profile_text", profile_texts))
    df.write_parquet(MOVIES_FILTERED_PATH)

    logger.info(f"Profile texts generated for {len(profile_texts):,} movies")
    return len(profile_texts)
