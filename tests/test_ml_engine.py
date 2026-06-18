"""Tests for ML engine functions."""

from unittest.mock import MagicMock, patch
import pytest
import numpy as np
import polars as pl

from src.ml.engine.search import (
    load_embeddings,
    get_model,
    cosine_search,
    get_raw_embeddings,
)
from src.ml.engine.recommend import get_recommendations
from src.ml.engine.questionnaire import (
    submit_questionnaire,
    _build_preference_text,
    embed_preference_text,
)
from src.database.models import UserMLState, QuestionnaireResponse

# --- Tests for search.py ---


@pytest.fixture
def mock_embeddings_data():
    df = pl.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "embedding_vector": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            "norm_bayesian_score": [0.5, 0.5, 0.5],
            "norm_vote_count": [0.5, 0.5, 0.5],
            "norm_popularity": [0.5, 0.5, 0.5],
            "norm_recency": [0.5, 0.5, 0.5],
            "vote_count": [1000, 200, 1500],
        }
    )
    return df


@patch("src.ml.engine.search.SentenceTransformer")
@patch("src.ml.engine.search.pl.read_parquet")
def test_load_embeddings(mock_read_parquet, mock_transformer, mock_embeddings_data):
    mock_read_parquet.return_value = mock_embeddings_data
    mock_model_inst = MagicMock()
    mock_transformer.return_value = mock_model_inst

    load_embeddings()

    assert get_model() == mock_model_inst

    raw_emb, ids = get_raw_embeddings()
    assert len(ids) == 3
    assert raw_emb.shape == (3, 2)

    res = cosine_search([1.0, 0.0])
    assert "similarity" in res.columns
    assert len(res) == 3


def test_search_not_loaded():
    import src.ml.engine.search as search

    search._model = None
    search._embeddings_matrix = None
    search._raw_embeddings = None
    search._movie_ids = None
    search._metadata = None

    with pytest.raises(RuntimeError):
        get_model()

    with pytest.raises(RuntimeError):
        cosine_search([1.0, 0.0])

    with pytest.raises(RuntimeError):
        get_raw_embeddings()


# --- Tests for recommend.py ---


@patch("src.ml.engine.recommend.cosine_search")
@patch("src.ml.engine.recommend.rank")
@patch("src.ml.engine.recommend.mmr_rerank")
@patch("src.ml.engine.recommend.get_raw_embeddings")
def test_get_recommendations(
    mock_get_raw, mock_mmr, mock_rank, mock_search, mock_embeddings_data
):
    mock_search.return_value = mock_embeddings_data
    mock_rank.return_value = mock_embeddings_data

    # mmr_rerank expects a DataFrame and returns one.
    mock_mmr.return_value = mock_embeddings_data

    # get_raw_embeddings returns (np.ndarray, list[int])
    mock_get_raw.return_value = (
        np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        [1, 2, 3],
    )

    res = get_recommendations([1.0, 0.0], k=3)

    assert len(res) == 3
    mock_search.assert_called_once()
    mock_rank.assert_called_once()
    mock_mmr.assert_called_once()
    mock_get_raw.assert_called_once()


# --- Tests for questionnaire.py ---


def test_build_preference_text():
    qm = {1: {"A": "action", "B": "comedy"}, 2: {"C": "fast-paced"}}
    answers = {1: ["A", "B"], 2: ["C"]}
    text = _build_preference_text(answers, qm)
    assert text == "The user enjoys films with action, comedy, fast-paced."


@patch("src.ml.engine.questionnaire.get_model")
def test_embed_preference_text(mock_get_model):
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([0.1, 0.2])
    mock_get_model.return_value = mock_model

    vector = embed_preference_text("test")
    assert vector == [0.1, 0.2]
    mock_model.encode.assert_called_once_with("test", show_progress_bar=False)


@patch("src.ml.engine.questionnaire._load_question_map")
@patch("src.ml.engine.questionnaire.get_model")
def test_submit_questionnaire_first_time(mock_get_model, mock_load, db_session):
    mock_load.return_value = {1: {"A": "action"}}
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([0.1] * 384)
    mock_get_model.return_value = mock_model

    from src.database.models import User

    user = User(email="q@example.com", name="Q", password_hash="hash")
    db_session.add(user)
    db_session.commit()

    res = submit_questionnaire(db_session, user.id, {1: ["A"]})
    assert res.preference_text == "The user enjoys films with action."
    assert res.is_active is True
    assert len(res.embedding_vector) == 384


@patch("src.ml.engine.questionnaire._load_question_map")
@patch("src.ml.engine.questionnaire.get_model")
def test_submit_questionnaire_retake(mock_get_model, mock_load, db_session):
    mock_load.return_value = {1: {"B": "comedy"}}
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([0.2] * 384)
    mock_get_model.return_value = mock_model

    from src.database.models import User

    user = User(email="retake@example.com", name="R", password_hash="hash")
    db_session.add(user)
    db_session.commit()

    old_res = QuestionnaireResponse(
        user_id=user.id,
        preference_text="old",
        embedding_vector=[0.1] * 384,
        is_active=True,
    )
    state = UserMLState(
        user_id=user.id, behaviour_confidence=0.8, weighted_signal_count=10
    )
    db_session.add_all([old_res, state])
    db_session.commit()

    new_res = submit_questionnaire(db_session, user.id, {1: ["B"]})

    assert new_res.preference_text == "The user enjoys films with comedy."

    # Check old is inactive
    db_session.refresh(old_res)
    assert old_res.is_active is False

    # Check state confidence penalty
    db_session.refresh(state)
    assert state.behaviour_confidence == 0.8 * 0.75
    assert state.weighted_signal_count == 10 * 0.75
