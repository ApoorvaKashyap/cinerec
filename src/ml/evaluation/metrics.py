"""Evaluation metrics and computation logic.

This module provides functions to calculate hit rates, NDCG, diversity,
and coverage for a batch of users, and to aggregate partial results.
"""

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
    """Averages the embedding vectors for a list of liked movies.

    Args:
        liked_movie_ids: A list of movie IDs the user has liked.
        embeddings_index: A dictionary mapping movie IDs to their embedding vectors.

    Returns:
        list[float] | None: The averaged embedding vector, or None if no vectors are found.
    """
    vectors = [
        embeddings_index[mid] for mid in liked_movie_ids if mid in embeddings_index
    ]
    if not vectors:
        return None
    n = len(vectors)
    return [sum(col) / n for col in zip(*vectors, strict=False)]


def _ndcg(hit: bool, rank: int) -> float:
    """Calculates NDCG for a single relevant item at a given rank.

    Args:
        hit: Whether the recommended item is a hit.
        rank: The rank of the item (1-indexed).

    Returns:
        float: The NDCG score.
    """
    if not hit:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def build_user_ratings_map(
    ratings: pl.DataFrame, user_ids: list[int]
) -> dict[int, pl.DataFrame]:
    """Pre-groups ratings by user ID for O(1) lookup during evaluation.

    Args:
        ratings: A Polars DataFrame containing user ratings.
        user_ids: A list of user IDs to include in the map.

    Returns:
        dict[int, pl.DataFrame]: A mapping of user IDs to their respective rating dataframes.
    """
    return {
        uid[0]: grp
        for uid, grp in ratings.filter(pl.col("user_id").is_in(user_ids)).group_by(
            "user_id"
        )
    }


def evaluate_batch(
    user_ids: list[int],
    user_ratings_map: dict[int, pl.DataFrame],
    embeddings_index: dict[int, list[float]],
    genres_index: dict[int, str],
) -> dict:
    """Evaluates the recommendation engine for a batch of users.

    Called by RQ worker tasks. Returns a partial results dict containing
    per-K hit/ndcg counts, recommended IDs, diversity scores, and evaluated
    count — ready to be aggregated.

    Args:
        user_ids: A list of user IDs in this batch.
        user_ratings_map: A dictionary mapping user IDs to their ratings.
        embeddings_index: A dictionary mapping movie IDs to embedding vectors.
        genres_index: A dictionary mapping movie IDs to their genres.

    Returns:
        dict: A dictionary of partial evaluation metrics.
    """
    max_k = max(EVAL_K_VALUES)
    hits: dict[int, int] = dict.fromkeys(EVAL_K_VALUES, 0)
    ndcg_scores: dict[int, float] = dict.fromkeys(EVAL_K_VALUES, 0.0)
    recommended_ids: list[int] = []
    diversity_scores: list[float] = []
    evaluated = 0

    for user_id in user_ids:
        user_ratings = user_ratings_map.get(user_id)
        if user_ratings is None:
            continue

        target_row = user_ratings.sort("rating", descending=True).head(1)
        target_id = target_row["tmdb_id"][0]

        remaining = user_ratings.filter(pl.col("tmdb_id") != target_id)
        liked_ids = remaining.filter(pl.col("rating") >= 4.0)["tmdb_id"].to_list()

        user_vector = _average_liked_embeddings(liked_ids, embeddings_index)
        if user_vector is None:
            continue

        seen_ids = remaining["tmdb_id"].to_list()

        try:
            recs = get_recommendations(
                questionnaire_vector=user_vector,
                exclude_movie_ids=seen_ids,
                k=max_k,
            )
        except Exception as e:
            logger.warning(f"Recommendation failed for user {user_id}: {e}")
            continue

        recommended_ids.extend(recs)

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

    return {
        "hits": hits,
        "ndcg_scores": ndcg_scores,
        "recommended_ids": recommended_ids,
        "diversity_scores": diversity_scores,
        "evaluated": evaluated,
    }


def aggregate_results(
    partial_results: list[dict],
    catalog_size: int,
) -> dict[str, float]:
    """Aggregates partial results from all batches into final metrics.

    Args:
        partial_results: A list of dicts returned by evaluate_batch().
        catalog_size: The total number of movies in the embedding catalog.

    Returns:
        dict[str, float]: A dictionary containing final metrics like hit_rate@K,
                          ndcg@K, coverage, and diversity.
    """
    hits: dict[int, int] = dict.fromkeys(EVAL_K_VALUES, 0)
    ndcg_scores: dict[int, float] = dict.fromkeys(EVAL_K_VALUES, 0.0)
    recommended_ids: set[int] = set()
    diversity_scores: list[float] = []
    evaluated = 0

    for partial in partial_results:
        for k in EVAL_K_VALUES:
            hits[k] += partial["hits"][k]
            ndcg_scores[k] += partial["ndcg_scores"][k]
        recommended_ids.update(partial["recommended_ids"])
        diversity_scores.extend(partial["diversity_scores"])
        evaluated += partial["evaluated"]

    if evaluated == 0:
        logger.error("No users could be evaluated across all batches")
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

    logger.info("Aggregated evaluation results:")
    for metric, value in results.items():
        logger.info(f"  {metric}: {value:.4f}")

    return results


def sample_users(ratings: pl.DataFrame) -> list[int]:
    """Samples up to MOVIELENS_EVAL_SAMPLE users from the ratings DataFrame.

    Args:
        ratings: A Polars DataFrame containing the loaded ratings.

    Returns:
        list[int]: A list of sampled user IDs.
    """
    user_ids = ratings["user_id"].unique().to_list()
    if len(user_ids) > MOVIELENS_EVAL_SAMPLE:
        user_ids = random.sample(user_ids, MOVIELENS_EVAL_SAMPLE)
    return user_ids


def load_indexes() -> tuple[dict[int, list[float]], dict[int, str], int]:
    """Loads embeddings and genres indexes from the Parquet file.

    Returns:
        tuple: A tuple containing the embeddings dictionary, the genres
               dictionary, and the catalog size.
    """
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
    return embeddings_index, genres_index, len(embeddings_index)
