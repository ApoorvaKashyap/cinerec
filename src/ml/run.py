"""CLI runner for the ML pipeline and evaluation tasks.

This module provides command-line endpoints to trigger the pipeline
rebuild or run the offline MovieLens evaluation suite.
"""

import sys

from loguru import logger


def main() -> None:
    """Parses command-line arguments and routes to the appropriate task.

    Expects 'pipeline' or 'evaluate <movielens_dir>' as arguments.
    """
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m src.ml.run pipeline")
        print("  python -m src.ml.run evaluate <movielens_dir>")
        sys.exit(1)

    command = sys.argv[1]

    if command == "pipeline":
        from src.ml.pipeline.build import build_pipeline

        result = build_pipeline()
        logger.info(f"Pipeline complete: {result}")

    elif command == "evaluate":
        if len(sys.argv) != 3:
            print("Usage: python -m src.ml.run evaluate <movielens_dir>")
            sys.exit(1)
        from src.ml.evaluation.eval_run import main as run_evaluation

        run_evaluation(sys.argv[2])

    else:
        print(f"Unknown command: {command}")
        print("Available commands: pipeline, evaluate")
        sys.exit(1)


if __name__ == "__main__":
    main()
