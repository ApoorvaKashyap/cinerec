import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture
def override_require_admin():
    from main import app
    from src.app.deps import require_admin
    from src.database.models import User

    def _override():
        return User(id=1, name="Admin", email="admin@test.com", role="admin")

    app.dependency_overrides[require_admin] = _override
    yield
    app.dependency_overrides.pop(require_admin, None)


def test_get_utils(client, override_require_admin):
    response = client.get("/utils/v1/")
    assert response.status_code == 200
    assert "available" in response.json()


def test_redis_health(client, override_require_admin):
    from main import app

    mock_queue = MagicMock()
    app.state.queue = mock_queue
    response = client.get("/utils/v1/redis")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@patch("src.routers.utils.Worker")
def test_worker_status(mock_worker, client, override_require_admin):
    from main import app

    mock_queue = MagicMock()
    app.state.queue = mock_queue

    mock_w = MagicMock()
    mock_w.name = "w1"
    mock_w.get_state.return_value = "idle"
    mock_w.get_current_job_id.return_value = None
    mock_w.queues = []
    mock_worker.all.return_value = [mock_w]

    response = client.get("/utils/v1/workers")
    assert response.status_code == 200
    assert response.json()["count"] == 1
