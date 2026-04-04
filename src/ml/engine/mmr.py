import numpy as np
import polars as pl

from src.ml.config import MMR_CANDIDATE_POOL, MMR_LAMBDA, TOP_K


def mmr_rerank(
    ranked: pl.DataFrame, user_vector: list[float], k: int = TOP_K
) -> pl.DataFrame:
    """
    Re-rank top candidates using Maximal Marginal Relevance.

    At each step selects the candidate that maximises:
        MMR = λ * sim(candidate, user) - (1 - λ) * max_sim(candidate, selected)

    Args:
        ranked:      DataFrame from rank(), must contain [movie_id, final_score,
                     embedding_vector] — note this requires embedding_vector to
                     be joined back in by the caller (recommend.py)
        user_vector: 384-dim user preference vector
        k:           Number of movies to return

    Returns:
        DataFrame of k rows in MMR-selected order with all original columns.
    """
    candidates = ranked.head(MMR_CANDIDATE_POOL)

    embeddings = np.array(candidates["embedding_vector"].to_list(), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    embeddings /= norms

    query = np.array(user_vector, dtype=np.float32)
    query_norm = np.linalg.norm(query)
    if query_norm > 0:
        query /= query_norm

    user_sims = embeddings @ query

    selected_indices: list[int] = []
    remaining = list(range(len(candidates)))

    for _ in range(min(k, len(candidates))):
        if not selected_indices:
            # First pick — highest similarity to user
            best = int(np.argmax(user_sims))
        else:
            selected_embeddings = embeddings[selected_indices]

            mmr_scores = []
            for i in remaining:
                relevance = MMR_LAMBDA * user_sims[i]
                redundancy = (1 - MMR_LAMBDA) * float(
                    np.max(embeddings[i] @ selected_embeddings.T)
                )
                mmr_scores.append(relevance - redundancy)

            best = remaining[int(np.argmax(mmr_scores))]
        selected_indices.append(best)
        remaining.remove(best)
    return candidates[selected_indices].drop("embedding_vector")
