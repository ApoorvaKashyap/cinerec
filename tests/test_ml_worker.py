"""Tests for ML worker tasks and CLI runner."""

from unittest.mock import MagicMock, patch
import pytest
import sys
import polars as pl

from src.ml.tasks.worker import (
    run_pipeline_rebuild,
    update_user_confidence,
    run_evaluation_batch,
    run_evaluation_aggregate,
)
from src.database.models import User, UserMLState


def test_run_pipeline_rebuild():
    with patch("src.ml.tasks.worker.build_pipeline") as mock_build:
        mock_build.return_value = {"catalog_size": 100}
        res = run_pipeline_rebuild()
        assert res["catalog_size"] == 100
        mock_build.assert_called_once()


def test_update_user_confidence(db_session):
    # Mock engine so it uses our test db
    with patch("src.ml.tasks.worker.Session") as mock_session_ctx:
        mock_session_ctx.return_value.__enter__.return_value = db_session

        user = User(email="w@example.com", name="W", password_hash="hash")
        db_session.add(user)
        db_session.commit()

        # Test signal that shouldn't do anything
        update_user_confidence(user.id, "unknown_signal")
        state = db_session.query(UserMLState).filter_by(user_id=user.id).first()
        assert state is None

        # Test signal that should increase confidence but not update behavior vector (is_positive=False)
        update_user_confidence(user.id, "explicit_rating", is_positive=False)
        state = db_session.query(UserMLState).filter_by(user_id=user.id).first()
        assert state is not None
        assert state.weighted_signal_count == 1.0  # explicit_rating weight is 1.0
        assert state.positive_signal_count == 0

        # Test positive signal
        with patch("src.ml.tasks.worker.pl.scan_parquet") as mock_scan:
            mock_df = pl.DataFrame({"movie_id": [1], "embedding_vector": [[0.1, 0.2]]})
            mock_scan.return_value.filter.return_value.select.return_value.collect.return_value = mock_df

            update_user_confidence(user.id, "watch_high", movie_id=1, is_positive=True)
            db_session.refresh(state)

            assert state.weighted_signal_count == 1.8  # watch_high weight is 0.8
            assert state.positive_signal_count == 1
            assert state.behaviour_vector is not None


@patch("src.ml.engine.search.load_embeddings")
@patch("src.ml.evaluation.movielens.load_movielens")
@patch("src.ml.evaluation.metrics.load_indexes")
@patch("src.ml.evaluation.metrics.build_user_ratings_map")
@patch("src.ml.evaluation.metrics.evaluate_batch")
def test_run_evaluation_batch(
    mock_eval, mock_build_map, mock_load_idx, mock_load_ml, mock_load_emb
):
    mock_load_idx.return_value = ({}, {}, [])
    mock_eval.return_value = {"evaluated": 10}

    res = run_evaluation_batch(1, [1, 2], "dummy/dir")

    assert res["evaluated"] == 10
    mock_load_emb.assert_called_once()
    mock_eval.assert_called_once()


@patch("redis.Redis")
@patch("rq.job.Job")
def test_run_evaluation_aggregate(mock_job, mock_redis, tmp_path):
    mock_redis_inst = MagicMock()
    mock_redis.return_value = mock_redis_inst

    mock_job1 = MagicMock()
    mock_job1.result = {"hits": 5}

    mock_job2 = MagicMock()
    mock_job2.result = None  # missing result

    mock_job.fetch.side_effect = [mock_job1, mock_job2]

    out_file = tmp_path / "results.json"

    with patch("src.ml.evaluation.metrics.aggregate_results") as mock_agg:
        mock_agg.return_value = {"final": 1.0}

        res = run_evaluation_aggregate(["job1", "job2"], 1000, str(out_file))

        assert res == {"final": 1.0}
        assert out_file.exists()

        # Check that it tried to fetch both
        assert mock_job.fetch.call_count == 2
        mock_agg.assert_called_once_with([{"hits": 5}], 1000)


from src.ml.run import main


@patch.object(sys, "argv", ["run.py", "pipeline"])
@patch("src.ml.pipeline.build.build_pipeline")
def test_run_main_pipeline(mock_build):
    mock_build.return_value = {"catalog_size": 10}
    main()
    mock_build.assert_called_once()


@patch.object(sys, "argv", ["run.py", "evaluate", "dummy/dir"])
@patch("src.ml.evaluation.eval_run.main")
def test_run_main_evaluate(mock_run):
    main()
    mock_run.assert_called_once_with("dummy/dir")


@patch.object(sys, "argv", ["run.py", "unknown"])
def test_run_main_unknown():
    with pytest.raises(SystemExit):
        main()


@patch.object(sys, "argv", ["run.py"])
def test_run_main_no_args():
    with pytest.raises(SystemExit):
        main()
