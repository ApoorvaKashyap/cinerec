import pytest
from src.database.models import User
from unittest.mock import patch
from main import app
from src.app.deps import require_admin


@pytest.fixture
def override_require_admin():
    def _override():
        return User(id=1, name="Admin", email="admin@example.com", role="admin")

    app.dependency_overrides[require_admin] = _override
    yield
    app.dependency_overrides.pop(require_admin, None)


from unittest.mock import MagicMock


def test_rebuild_pipeline(client, override_require_admin):
    mock_queue = MagicMock()
    app.state.queue = mock_queue
    mock_queue.enqueue.return_value.id = "job123"
    response = client.post("/data/v1/pipeline/rebuild")
    assert response.status_code == 200 or response.status_code == 202
    assert response.json()["job_id"] == "job123"


# The endpoint /data/v1/pipeline/status is not in data.py! Wait, data.py only has /ingestion, /pipeline/rebuild, /evaluation/run, /evaluation/stream/{job_id}
# Let's test /ingestion instead
@patch("src.routers.data.convert_to_parquet")
def test_ingestion(mock_convert, client, override_require_admin):
    mock_convert.return_value = 1  # success exit code
    response = client.post("/data/v1/ingestion", files={"file": ("test.csv", b"dummy")})
    assert response.status_code == 200
    assert response.json()["status"] == "success"


@patch("src.routers.data.convert_to_parquet")
def test_ingestion_failure(mock_convert, client, override_require_admin):
    mock_convert.return_value = 0  # error exit code
    response = client.post("/data/v1/ingestion", files={"file": ("test.csv", b"dummy")})
    assert response.status_code == 200
    assert response.json()["status"] == "error"


def test_trigger_evaluation(client, override_require_admin):
    with (
        patch("src.ml.evaluation.metrics.sample_users") as mock_sample,
        patch("src.ml.evaluation.metrics.load_indexes") as mock_index,
    ):
        mock_sample.return_value = [1, 2, 3]
        mock_index.return_value = (None, None, 10)

        mock_queue = MagicMock()
        app.state.queue = mock_queue
        mock_queue.enqueue.return_value.id = "agg123"

        # Note: load_movielens is a local import, so we can't easily patch it unless we patch it in its source module
        with patch("src.ml.evaluation.movielens.load_movielens") as mock_load:
            mock_load.return_value = []
            response = client.post("/data/v1/evaluation/run?movielens_dir=test_dir")
            assert response.status_code == 200
            assert response.json()["job_id"] == "agg123"


def test_stream_evaluation(client, override_require_admin):
    # Streaming response is harder to test completely in client without async stream
    # but we can just check if it returns 200 for the endpoint connection
    response = client.get("/data/v1/evaluation/stream/job123")
    assert response.status_code == 200
