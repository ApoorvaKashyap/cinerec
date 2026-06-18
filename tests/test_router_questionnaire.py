import pytest
from src.database.models import User, QuestionnaireResponse, QuestionnaireAnswer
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


def test_get_status(client, db_session, override_get_current_user):
    q = QuestionnaireResponse(
        user_id=1,
        preference_text="Action",
        embedding_vector=[0.1] * 384,
        is_active=True,
    )
    db_session.add(q)
    db_session.commit()
    response = client.get("/api/v1/questionnaire/status")
    assert response.status_code == 200
    assert response.json()["completed"] == True


# No /questions endpoint in router


def test_get_answers(client, db_session, override_get_current_user):
    q = QuestionnaireResponse(
        user_id=1,
        preference_text="Action",
        embedding_vector=[0.1] * 384,
        is_active=True,
    )
    db_session.add(q)
    db_session.commit()
    a = QuestionnaireAnswer(response_id=q.id, question_id=1, answer_keys=["A", "B"])
    db_session.add(a)
    db_session.commit()
    response = client.get("/api/v1/questionnaire/answers")
    assert response.status_code == 200
    assert "A" in str(response.json()["answers"]["1"])


@patch("src.routers.questionnaire.submit_questionnaire")
def test_submit_answers(mock_submit, client, db_session, override_get_current_user):
    # submit_questionnaire_route checks for valid answers
    # Valid answer payload: all questions 1-10 with A, B, C, or D
    valid_answers = {str(i): ["A"] for i in range(1, 11)}
    response = client.post(
        "/api/v1/questionnaire/submit", json={"answers": valid_answers}
    )
    assert response.status_code == 201
