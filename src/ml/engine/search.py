import numpy as np
import polars as pl
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.ml.config import EMBEDDING_MODEL, EMBEDDINGS_PATH

# Module-level cache — loaded once at startup
_movie_ids: np.ndarray | None = None
_embeddings_matrix: np.ndarray | None = None  # L2-normalised, for cosine search
_raw_embeddings: np.ndarray | None = None  # unnormalised, for MMR
_metadata: pl.DataFrame | None = None
_model: SentenceTransformer | None = None


def load_embeddings() -> None:
    """
    Load movie_embeddings.parquet into memory, cache the normalised
    embeddings matrix, and load the sentence-transformer model.
    Called once at application startup.
    """
    global _movie_ids, _embeddings_matrix, _raw_embeddings, _metadata, _model

    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    _model = SentenceTransformer(EMBEDDING_MODEL)

    logger.info(f"Loading embeddings from {EMBEDDINGS_PATH}")
    df = pl.read_parquet(EMBEDDINGS_PATH)

    _movie_ids = df["movie_id"].to_numpy()

    # Stack list-of-lists into a (n_movies, 384) float32 matrix
    _raw_embeddings = np.array(df["embedding_vector"].to_list(), dtype=np.float32)

    # L2-normalise rows so cosine similarity reduces to a dot product
    norms = np.linalg.norm(_raw_embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    _embeddings_matrix = _raw_embeddings / norms

    # Retain ranking signals for the scoring step
    _metadata = df.drop("embedding_vector")

    logger.info(f"Embeddings loaded — {len(_movie_ids):,} movies in catalog")


def get_model() -> SentenceTransformer:
    """Return the cached sentence-transformer model."""
    if _model is None:
        raise RuntimeError("Model not loaded — call load_embeddings() at startup")
    return _model


def cosine_search(user_vector: list[float]) -> pl.DataFrame:
    """
    Compute cosine similarity between user_vector and every movie embedding.

    Args:
        user_vector: 384-dim preference vector (questionnaire or behaviour)

    Returns:
        Polars DataFrame with columns [movie_id, similarity, norm_bayesian_score,
        norm_vote_count, norm_popularity, norm_recency, vote_count, genres],
        sorted by similarity descending.
    """
    if _embeddings_matrix is None or _movie_ids is None or _metadata is None:
        raise RuntimeError("Embeddings not loaded — call load_embeddings() at startup")

    query = np.array(user_vector, dtype=np.float32)
    norm = np.linalg.norm(query)
    if norm > 0:
        query = query / norm

    # Dot product against pre-normalised matrix = cosine similarity
    similarities = (_embeddings_matrix @ query).astype(np.float64)

    results = _metadata.with_columns(pl.Series("similarity", similarities)).sort(
        "similarity", descending=True
    )

    return results


def get_raw_embeddings() -> tuple[np.ndarray, list[int]]:
    """
    Return the raw (unnormalised) embeddings matrix and corresponding
    movie IDs. Used by MMR to avoid re-reading from disk.
    """
    if _raw_embeddings is None or _movie_ids is None:
        raise RuntimeError("Embeddings not loaded — call load_embeddings() at startup")
    return _raw_embeddings, _movie_ids.tolist()
