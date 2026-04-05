import datetime
import json
import math

import numpy as np
import polars as pl
from loguru import logger
from sqlalchemy.orm import Session

from src.database.connection import engine
from src.database.models import UserMLState
from src.ml.config import (
    CONFIDENCE_LAMBDA,
    EMBEDDINGS_PATH,
    SIGNAL_WEIGHTS,
)
from src.ml.pipeline.build import build_pipeline


def run_pipeline_rebuild() -> dict[str, float | int]:
    """
    RQ task — run the full ML pipeline rebuild.
    Enqueued by the admin endpoint, runs in the background.
    """
    logger.info("RQ task: pipeline rebuild started")
    result = build_pipeline()
    logger.info(f"RQ task: pipeline rebuild complete — {result}")
    return result


def update_user_confidence(
    user_id: int,
    signal_type: str,
    movie_id: int | None = None,
    is_positive: bool = False,
) -> None:
    """
    RQ task — update a user's ML state after a behavioural signal.

    Args:
        user_id:     ID of the user
        signal_type: one of SIGNAL_WEIGHTS keys — explicit_rating, watch_high,
                     watch_mid, watchlist_add, watch_low
        movie_id:    TMDB movie ID, required when is_positive=True
        is_positive: True if the signal indicates the user liked the movie
                     (rating >= 4 or watch_completion > 80%). When True the
                     movie embedding is folded into the behaviour vector as a
                     running average.
    """
    weight = SIGNAL_WEIGHTS.get(signal_type, 0.0)
    if weight == 0.0:
        return

    with Session(engine) as session:
        state = session.query(UserMLState).filter_by(user_id=user_id).first()

        if state is None:
            state = UserMLState(
                user_id=user_id,
                behaviour_confidence=0.0,
                weighted_signal_count=0.0,
                behaviour_vector=None,
            )
            session.add(state)

        state.weighted_signal_count += weight
        state.behaviour_confidence = 1 - math.exp(
            -CONFIDENCE_LAMBDA * state.weighted_signal_count
        )

        if is_positive and movie_id is not None:
            _update_behaviour_vector(state, movie_id)
            state.positive_signal_count += 1

        session.commit()
        logger.info(
            f"User {user_id} confidence updated: "
            f"{state.behaviour_confidence:.4f} "
            f"(signal={signal_type}, n={state.weighted_signal_count:.2f})"
        )


def _update_behaviour_vector(state: UserMLState, movie_id: int) -> None:
    """
    Fold a liked movie's embedding into the user's behaviour vector
    using an incremental running average:
        new_vector = (old_vector * n + movie_embedding) / (n + 1)
    where n is the number of positive signals so far.
    """
    embeddings_df = (
        pl.scan_parquet(EMBEDDINGS_PATH)
        .filter(pl.col("movie_id") == movie_id)
        .select("embedding_vector")
        .collect()
    )

    if embeddings_df.is_empty():
        logger.warning(
            f"No embedding found for movie_id={movie_id}, skipping vector update"
        )
        return

    movie_embedding = np.array(embeddings_df["embedding_vector"][0], dtype=np.float32)

    if state.behaviour_vector is None:
        state.behaviour_vector = movie_embedding.tolist()
    else:
        current = np.array(state.behaviour_vector, dtype=np.float32)
        # n = positive signals before this one — incremented by caller
        # after this returns
        n = state.positive_signal_count
        updated = (current * n + movie_embedding) / (n + 1)
        state.behaviour_vector = updated.tolist()


def run_evaluation_batch(
    batch_id: int,
    user_ids: list[int],
    movielens_dir: str,
) -> dict:
    """
    RQ task — evaluate a batch of users and return partial results.
    Each worker loads its own embeddings and ratings independently.

    Args:
        batch_id:     index of this batch (for logging)
        user_ids:     list of MovieLens user IDs to evaluate
        movielens_dir: path to MovieLens dataset directory

    Returns:
        Partial results dict from evaluate_batch()
    """
    from src.ml.engine.search import load_embeddings
    from src.ml.evaluation.metrics import (
        build_user_ratings_map,
        evaluate_batch,
        load_indexes,
    )
    from src.ml.evaluation.movielens import load_movielens

    logger.info(f"RQ task: evaluation batch {batch_id} started — {len(user_ids)} users")

    load_embeddings()

    ratings = load_movielens(movielens_dir)
    embeddings_index, genres_index, _ = load_indexes()
    user_ratings_map = build_user_ratings_map(ratings, user_ids)

    result = evaluate_batch(user_ids, user_ratings_map, embeddings_index, genres_index)
    logger.info(
        f"RQ task: evaluation batch {batch_id} complete — "
        f"{result['evaluated']} evaluated"
    )
    return result


def run_evaluation_aggregate(
    batch_job_ids: list[str],
    catalog_size: int,
    output_path: str,
) -> dict[str, float]:
    """
    RQ task — aggregate partial results from all evaluation batches
    and write final metrics to evaluation_results.json.

    Depends on all batch jobs completing first — enqueue with
    depends_on=batch_jobs in the router.

    Args:
        batch_job_ids: RQ job IDs of all completed batch jobs
        catalog_size:  total movies in embedding catalog
        output_path:   absolute path to write evaluation_results.json

    Returns:
        Final metrics dict.
    """
    from redis import Redis
    from rq.job import Job

    from src.constants import REDIS_HOST, REDIS_PORT
    from src.ml.evaluation.metrics import aggregate_results

    logger.info(f"RQ task: aggregating results from {len(batch_job_ids)} batches")

    redis_conn = Redis(host=REDIS_HOST, port=REDIS_PORT)
    partial_results = []

    for job_id in batch_job_ids:
        try:
            job = Job.fetch(job_id, connection=redis_conn)
            if job.result is not None:
                partial_results.append(job.result)
            else:
                logger.warning(f"Batch job {job_id} has no result — skipping")
        except Exception as e:
            logger.warning(f"Could not fetch batch job {job_id}: {e}")

    results = aggregate_results(partial_results, catalog_size)

    output = {
        "evaluated_at": datetime.datetime.utcnow().isoformat(),
        "metrics": results,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Evaluation results written to {output_path}")
    return results
