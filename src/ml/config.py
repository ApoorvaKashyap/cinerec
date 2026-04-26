"""Configuration parameters for the Machine Learning layer.

This module defines paths, model selections, hyperparameters, and thresholds
used across the recommendation engine, filtering pipeline, and evaluation logic.
"""

from src.constants import PARQUET_DIR

# Paths
EMBEDDINGS_PATH = PARQUET_DIR / "movie_embeddings.parquet"
MOVIES_FILTERED_PATH = PARQUET_DIR / "movies_filtered.parquet"

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 512

# Catalog Filetring Threshold
MIN_VOTE_COUNT = 100
MIN_VOTE_AVERAGE = 5.0
MIN_RUNTIME = 40
MAX_RUNTIME = 300
MIN_RELEASE_YEAR = 1900

# Bayesian score — m in the IMDB formula: bayesian = (v/(v+m))*R + (m/(v+m))*C
BAYESIAN_MIN_VOTES = 100


# Dual-band ranking
# Standard band (vote_count >= POPULAR_THRESHOLD):
#   0.65*similarity + 0.15*bayesian + 0.10*vote_count + 0.05*popularity + 0.05*recency
# Hidden gem band (vote_count < POPULAR_THRESHOLD):
#   0.80*similarity + 0.15*bayesian + 0.05*vote_count
POPULAR_THRESHOLD = 1000

STANDARD_WEIGHTS = {
    "similarity": 0.65,
    "bayesian_score": 0.15,
    "vote_count": 0.10,
    "popularity": 0.05,
    "recency": 0.05,
}

HIDDEN_GEM_WEIGHTS = {
    "similarity": 0.80,
    "bayesian_score": 0.15,
    "vote_count": 0.05,
    "popularity": 0.00,
    "recency": 0.00,
}

# MMR re-ranking — lambda=0.7 is relevance-leaning but still diverse
MMR_LAMBDA = 0.7
TOP_K = 20
MMR_CANDIDATE_POOL = 100

# Confidence scoring — confidence = 1 - exp(-CONFIDENCE_LAMBDA * weighted_signal_count)
CONFIDENCE_LAMBDA = 0.1

# Signal weights toward weighted_signal_count
SIGNAL_WEIGHTS = {
    "explicit_rating": 1.0,
    "watch_high": 0.8,  # watched > 80%
    "watch_mid": 0.3,  # watched 40–80%
    "watchlist_add": 0.2,
    "watch_low": 0.0,  # watched < 40% — ambiguous, ignored
}

# On questionnaire retake: confidence *= RETAKE_CONFIDENCE_PENALTY
RETAKE_CONFIDENCE_PENALTY = 0.75

# Evaluation
MOVIELENS_MIN_RATINGS = 20
MOVIELENS_EVAL_SAMPLE = 2000
EVAL_K_VALUES = [10, 20]
