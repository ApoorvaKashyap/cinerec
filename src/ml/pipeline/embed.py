"""Generates and stores sentence embeddings for movies.

This module uses a pre-trained SentenceTransformer model to encode
movie profile texts into high-dimensional vectors, saving them to a
Parquet file along with normalized metadata for fast retrieval.
"""

import shutil

import polars as pl
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.ml.config import (
    BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    MOVIES_FILTERED_PATH,
)


def generate_embeddings() -> None:
    """Encodes movie profile texts using a sentence-transformer model.

    Writes the resulting embeddings and metadata to a Parquet file atomically.
    If an existing embeddings file is present, it is backed up before the
    build starts. On failure, the backup is restored and the exception is
    re-raised.

    Output schema includes: movie_id, embedding_vector, norm_bayesian_score,
    norm_vote_count, norm_popularity, norm_recency, vote_count, genres.
    """

    tmp_path = EMBEDDINGS_PATH.with_suffix(".tmp.parquet")
    backup_path = EMBEDDINGS_PATH.with_suffix(".backup.parquet")

    if EMBEDDINGS_PATH.exists():
        shutil.copy2(EMBEDDINGS_PATH, backup_path)
        logger.info(f"Existing embeddings backed up to {backup_path}")

    try:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        model = SentenceTransformer(EMBEDDING_MODEL)

        df = pl.read_parquet(MOVIES_FILTERED_PATH)
        texts = df["profile_text"].to_list()
        movie_ids = df["id"].to_list()
        total = len(texts)

        logger.info(f"Encoding {total:,} movies in batches of {BATCH_SIZE}")

        all_embeddings: list[list[float]] = []

        for start in range(0, total, BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            vectors = model.encode(batch, show_progress_bar=True)
            all_embeddings.extend(vectors.tolist())

            if (start // BATCH_SIZE) % 10 == 0:
                logger.info(f"Encoded {min(start + BATCH_SIZE, total):,} / {total:,}")

        embeddings_df = pl.DataFrame(
            {
                "movie_id": movie_ids,
                "embedding_vector": all_embeddings,
                "norm_bayesian_score": df["norm_bayesian_score"].to_list(),
                "norm_vote_count": df["norm_vote_count"].to_list(),
                "norm_popularity": df["norm_popularity"].to_list(),
                "norm_recency": df["norm_recency"].to_list(),
                "vote_count": df["vote_count"].to_list(),
                "genres": df["genres"].to_list(),
            }
        )

        embeddings_df.write_parquet(tmp_path)
        tmp_path.rename(EMBEDDINGS_PATH)
        logger.info(f"Embeddings written to {EMBEDDINGS_PATH}")

        if backup_path.exists():
            backup_path.unlink()
            logger.info("Backup removed after successful build")
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        if tmp_path.exists():
            tmp_path.unlink()
        if backup_path.exists():
            backup_path.rename(EMBEDDINGS_PATH)
            logger.warning("Restored embeddings from backup")
        raise
