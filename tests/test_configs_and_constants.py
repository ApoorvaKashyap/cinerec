"""Comprehensive tests for constants and configuration modules."""


class TestConstants:
    """Tests for constants module."""

    def test_themes_enum_values(self):
        """Test THEMES enum has correct values."""
        from src.constants import THEMES

        assert THEMES.Light.value == 2
        assert THEMES.Dark.value == 1
        assert THEMES.System.value == 0

    def test_jwt_constants(self):
        """Test JWT-related constants."""
        from src.constants import (
            ALGORITHM,
            ACCESS_TOKEN_EXPIRE_MINUTES,
            REFRESH_TOKEN_EXPIRE_DAYS,
        )

        assert ALGORITHM == "HS256"
        assert ACCESS_TOKEN_EXPIRE_MINUTES == 60
        assert REFRESH_TOKEN_EXPIRE_DAYS == 7

    def test_questionnaire_constants(self):
        """Test questionnaire constants."""
        from src.constants import TOTAL_QUESTIONS, VALID_KEYS

        assert TOTAL_QUESTIONS == 10
        assert VALID_KEYS == {"A", "B", "C", "D"}

    def test_redis_constants(self):
        """Test Redis configuration constants."""
        from src.constants import REDIS_HOST, REDIS_PORT

        assert REDIS_HOST == "localhost"
        assert REDIS_PORT == 6379

    def test_avatar_settings(self):
        """Test avatar-related constants."""
        from src.constants import ALLOWED_IMAGE_TYPES, MAX_AVATAR_SIZE

        assert "image/jpeg" in ALLOWED_IMAGE_TYPES
        assert "image/png" in ALLOWED_IMAGE_TYPES
        assert MAX_AVATAR_SIZE == 2 * 1024 * 1024

    def test_tmdb_image_base(self):
        """Test TMDB image base URL."""
        from src.constants import TMDB_IMAGE_BASE

        assert TMDB_IMAGE_BASE == "https://image.tmdb.org/t/p/w500"


class TestMLConfig:
    """Tests for ML configuration module."""

    def test_model_config(self):
        """Test ML model configuration."""
        from src.ml.config import MODEL_NAME, EMBEDDING_DIM

        assert MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
        assert EMBEDDING_DIM == 384

    def test_search_config(self):
        """Test search configuration."""
        from src.ml.config import TOP_K_CANDIDATES, DIVERSITY_LAMBDA

        assert TOP_K_CANDIDATES == 100
        assert DIVERSITY_LAMBDA == 0.7

    def test_ranking_config(self):
        """Test ranking configuration."""
        from src.ml.config import (
            POPULARITY_THRESHOLD,
            VOTE_COUNT_THRESHOLD,
            HIDDEN_GEM_BOOST,
            STANDARD_RECENCY_WEIGHT,
        )

        assert POPULARITY_THRESHOLD == 50
        assert VOTE_COUNT_THRESHOLD == 500
        assert HIDDEN_GEM_BOOST == 1.5
        assert STANDARD_RECENCY_WEIGHT == 0.1

    def test_evaluation_config(self):
        """Test evaluation configuration."""
        from src.ml.config import EVAL_K_VALUES, EVAL_SAMPLE_SIZE

        assert isinstance(EVAL_K_VALUES, list)
        assert 5 in EVAL_K_VALUES
        assert 10 in EVAL_K_VALUES
        assert EVAL_SAMPLE_SIZE == 100


class TestMLInit:
    """Tests for ML __init__ module."""

    def test_ml_module_imports(self):
        """Test ML module can be imported."""
        import src.ml

        assert src.ml is not None

    def test_ml_engine_imports(self):
        """Test ML engine module can be imported."""
        import src.ml.engine

        assert src.ml.engine is not None

    def test_ml_pipeline_imports(self):
        """Test ML pipeline module can be imported."""
        import src.ml.pipeline

        assert src.ml.pipeline is not None


class TestAppInit:
    """Tests for app __init__ modules."""

    def test_app_module_imports(self):
        """Test app module can be imported."""
        import src.app

        assert src.app is not None

    def test_database_module_imports(self):
        """Test database module can be imported."""
        import src.database

        assert src.database is not None

    def test_routers_module_imports(self):
        """Test routers module can be imported."""
        import src.routers

        assert src.routers is not None

    def test_utils_module_imports(self):
        """Test utils module can be imported."""
        import src.utils

        assert src.utils is not None
