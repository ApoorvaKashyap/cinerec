import pytest
from src.database.models import User, WatchHistory
from unittest.mock import patch
from main import app
from src.app.deps import get_current_user


@pytest.fixture
def override_get_current_user():
    def _override():
        return User(id=1, name="User", email="user@example.com", role="user")

    app.dependency_overrides[get_current_user] = _override
    yield
    app.dependency_overrides.pop(get_current_user, None)


@patch("src.routers.watch_history.get_lazy_frame")
def test_submit_watch_event(mock_get_lf, client, db_session, override_get_current_user):
    import polars as pl
    from unittest.mock import MagicMock

    mock_queue = MagicMock()
    app.state.queue = mock_queue
    mock_get_lf.return_value = pl.LazyFrame({"id": [1], "genres": ["Action"]})

    response = client.post(
        "/api/v1/history/", json={"movie_id": 1, "completion": "completed"}
    )
    assert response.status_code == 201
    assert response.json()["watch_completion_pct"] == 1.0


def test_get_watch_history(client, db_session, override_get_current_user):
    w = WatchHistory(
        user_id=1, movie_id=1, watch_completion_pct=1.0, genre_tag="Action"
    )
    db_session.add(w)
    db_session.commit()
    response = client.get("/api/v1/history/")
    assert response.status_code == 200
    assert len(response.json()) >= 1
