import json
import sys
from datetime import datetime

from loguru import logger

from src.constants import PARQUET_PATH
from src.ml.engine.search import load_embeddings
from src.ml.evaluation.metrics import run_evaluation
from src.ml.evaluation.movielens import load_movielens


def main(movielens_dir: str) -> None:
    load_embeddings()

    ratings = load_movielens(movielens_dir)
    results = run_evaluation(ratings)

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
