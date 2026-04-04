import math
import random

import polars as pl
from loguru import logger

from src.ml.config import (
    EMBEDDINGS_PATH,
    EVAL_K_VALUES,
    MOVIELENS_EVAL_SAMPLE,
)
from src.ml.engine.recommend import get_recommendations


def _average_liked_embeddings(
    liked_movie_ids: list[int],
    embeddings_index: dict[int, list[float]],
) -> list[float] | None:
    """
    Average the embeddings of liked movies to form a user vector.
    Returns None if none of the liked movies are in the catalog.
    """
    vectors = [
        embeddings_index[mid] for mid in liked_movie_ids if mid in embeddings_index
    ]
    if not vectors:
        return None
    n = len(vectors)
    return [sum(v[i] for v in vectors) / n for i in range(len(vectors[0]))]


def _ndcg(hit: bool, rank: int) -> float:
    """NDCG for a single relevant item at a given rank (1-indexed)."""
    if not hit:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def run_evaluation(ratings: pl.DataFrame) -> dict[str, float]:
    """
    Run leave-one-out evaluation against the recommendation pipeline.

    For each sampled user:
        1. Hold out their highest-rated catalog movie as the target
        2. Average embeddings of remaining liked movies (rating >= 4)
           to form a user vector
        3. Run get_recommendations() excluding already-seen movies
        4. Check if the target appears in top-K results

    Args:
        ratings: DataFrame from load_movielens() with [user_id, tmdb_id, rating]

    Returns:
        Dict of metric name → value for all K values in EVAL_K_VALUES,
        plus coverage and diversity.
    """
    logger.info("Loading embeddings index for evaluation")
    embeddings_df = pl.read_parquet(
        EMBEDDINGS_PATH, columns=["movie_id", "embedding_vector", "genres"]
    )
    embeddings_index: dict[int, list[float]] = {
        row["movie_id"]: row["embedding_vector"]
        for row in embeddings_df.iter_rows(named=True)
    }
    genres_index: dict[int, str] = {
        row["movie_id"]: row["genres"] for row in embeddings_df.iter_rows(named=True)
    }
    catalog_size = len(embeddings_index)

    user_ids = ratings["user_id"].unique().to_list()
    if len(user_ids) > MOVIELENS_EVAL_SAMPLE:
        user_ids = random.sample(user_ids, MOVIELENS_EVAL_SAMPLE)
    logger.info(f"Evaluating {len(user_ids):,} users")

    max_k = max(EVAL_K_VALUES)
    hits: dict[int, int] = dict.fromkeys(EVAL_K_VALUES, 0)
    ndcg_scores: dict[int, float] = dict.fromkeys(EVAL_K_VALUES, 0.0)
    recommended_ids: set[int] = set()
    diversity_scores: list[float] = []
    evaluated = 0

    for user_id in user_ids:
        user_ratings = ratings.filter(pl.col("user_id") == user_id)

        # Hold out highest-rated movie as target
        target_row = user_ratings.sort("rating", descending=True).head(1)
        target_id = target_row["tmdb_id"][0]

        remaining = user_ratings.filter(pl.col("tmdb_id") != target_id)
        liked_ids = remaining.filter(pl.col("rating") >= 4.0)["tmdb_id"].to_list()

        user_vector = _average_liked_embeddings(liked_ids, embeddings_index)
        if user_vector is None:
            continue

        seen_ids = user_ratings["tmdb_id"].to_list()

        try:
            recs = get_recommendations(
                questionnaire_vector=user_vector,
                exclude_movie_ids=seen_ids,
                k=max_k,
            )
        except Exception as e:
            logger.warning(f"Recommendation failed for user {user_id}: {e}")
            continue

        recommended_ids.update(recs)

        # Genre diversity — unique genres across top-K results
        genre_set: set[str] = set()
        for mid in recs:
            if mid in genres_index:
                for g in genres_index[mid].split(","):
                    g = g.strip()
                    if g:
                        genre_set.add(g)
        diversity_scores.append(len(genre_set))

        for k in EVAL_K_VALUES:
            top_k = recs[:k]
            if target_id in top_k:
                hits[k] += 1
                rank = top_k.index(target_id) + 1
                ndcg_scores[k] += _ndcg(True, rank)

        evaluated += 1

    if evaluated == 0:
        logger.error("No users could be evaluated")
        return {}

    results: dict[str, float] = {}
    for k in EVAL_K_VALUES:
        results[f"hit_rate@{k}"] = hits[k] / evaluated
        results[f"ndcg@{k}"] = ndcg_scores[k] / evaluated

    results["coverage"] = len(recommended_ids) / catalog_size
    results["diversity"] = (
        sum(diversity_scores) / len(diversity_scores) if diversity_scores else 0.0
    )
    results["n_evaluated"] = float(evaluated)

    logger.info("Evaluation results:")
    for metric, value in results.items():
        logger.info(f"  {metric}: {value:.4f}")

    return results
