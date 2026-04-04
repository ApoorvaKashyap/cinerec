import json
import sys
from datetime import datetime

from loguru import logger

from src.constants import PARQUET_PATH
from src.ml.engine.search import load_embeddings
from src.ml.evaluation.metrics import (
    aggregate_results,
    build_user_ratings_map,
    evaluate_batch,
    load_indexes,
    sample_users,
)
from src.ml.evaluation.movielens import load_movielens

BATCH_SIZE = 100


def main(movielens_dir: str) -> None:
    load_embeddings()

    ratings = load_movielens(movielens_dir)
    user_ids = sample_users(ratings)
    embeddings_index, genres_index, catalog_size = load_indexes()

    batches = [
        user_ids[i : i + BATCH_SIZE] for i in range(0, len(user_ids), BATCH_SIZE)
    ]
    logger.info(f"Evaluating {len(user_ids)} users across {len(batches)} batches")

    partial_results = []
    for batch_id, batch in enumerate(batches):
        logger.info(f"Running batch {batch_id + 1}/{len(batches)}")
        user_ratings_map = build_user_ratings_map(ratings, batch)
        result = evaluate_batch(batch, user_ratings_map, embeddings_index, genres_index)
        partial_results.append(result)

    results = aggregate_results(partial_results, catalog_size)

    if not results:
        logger.error("Evaluation produced no results")
        sys.exit(1)

    output = {
        "evaluated_at": datetime.utcnow().isoformat(),
        "metrics": results,
    }

    output_path = PARQUET_PATH / "evaluation_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Results written to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.ml.evaluation.eval_run <movielens_dir>")
        sys.exit(1)
    main(sys.argv[1])
