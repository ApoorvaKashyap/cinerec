"""End-to-end recommendation pipeline.

This module combines user vectors, performs cosine similarity search,
applies the dual-band ranking formula, and finalizes the top-K list
using MMR diversification.
"""

import numpy as np
import polars as pl

from src.ml.config import TOP_K
from src.ml.engine.mmr import mmr_rerank
from src.ml.engine.rank import rank
from src.ml.engine.search import cosine_search, get_raw_embeddings


def _blend_vectors(
    questionnaire_vector: list[float],
    behaviour_vector: list[float] | None,
    behaviour_confidence: float,
) -> list[float]:
    """Blends questionnaire and behaviour vectors.

    Uses confidence as the weight for the behaviour vector:
        user_vector = (1 - confidence) * questionnaire + confidence * behaviour
    Falls back to questionnaire vector if behaviour_vector is None.

    Args:
        questionnaire_vector: The base 384-dim embedding from the questionnaire.
        behaviour_vector: The 384-dim running average of liked movies.
        behaviour_confidence: Float in [0, 1] representing weight of behaviour.

    Returns:
        list[float]: The blended 384-dim vector.
    """
    if behaviour_vector is None or behaviour_confidence == 0.0:
        return questionnaire_vector

    q = np.array(questionnaire_vector, dtype=np.float32)
    b = np.array(behaviour_vector, dtype=np.float32)
    blended = (1 - behaviour_confidence) * q + behaviour_confidence * b
    return blended.tolist()


def get_recommendations(
    questionnaire_vector: list[float],
    behaviour_vector: list[float] | None = None,
    behaviour_confidence: float = 0.0,
    k: int = TOP_K,
    exclude_movie_ids: list[int] | None = None,
) -> list[int]:
    """Runs the full recommendation pipeline for a user.

    Args:
        questionnaire_vector: 384-dim embedding from the questionnaire response.
        behaviour_vector: 384-dim behaviour-derived user vector, or None.
        behaviour_confidence: Weight toward the behaviour vector [0, 1].
        k: Number of recommendations to return. Defaults to TOP_K.
        exclude_movie_ids: List of movie IDs to exclude from results.

    Returns:
        list[int]: An ordered list of recommended movie IDs.
    """
    user_vector = _blend_vectors(
        questionnaire_vector, behaviour_vector, behaviour_confidence
    )

    results = cosine_search(user_vector)

    if exclude_movie_ids:
        results = results.filter(~pl.col("movie_id").is_in(exclude_movie_ids))

    ranked = rank(results)

    # Join embedding vectors back in for MMR from in-memory cache
    raw_embeddings, movie_ids = get_raw_embeddings()
    embeddings_df = pl.DataFrame(
        {
            "movie_id": movie_ids,
            "embedding_vector": pl.Series(raw_embeddings.tolist()),
        }
    )
    ranked = ranked.join(embeddings_df, on="movie_id", how="left")

    final = mmr_rerank(ranked, user_vector, k=k)

    return final["movie_id"].to_list()
