"""Tests for database connection and setup."""

from unittest.mock import MagicMock, patch

from sqlalchemy.orm import Session

from src.database.connection import create_db_and_tables, get_session


def test_get_session():
    # Mock the engine to avoid making real connections in this unit test
    with patch("src.database.connection.engine") as mock_engine:
        mock_session_inst = MagicMock(spec=Session)
        with patch(
            "src.database.connection.Session", return_value=mock_session_inst
        ) as MockSessionCls:
            mock_session_inst.__enter__.return_value = mock_session_inst
            gen = get_session()
            session = next(gen)
            assert session == mock_session_inst
            MockSessionCls.assert_called_once_with(mock_engine)


def test_create_db_and_tables():
    with patch("src.database.connection.inspect") as mock_inspect:
        with patch("src.database.connection.engine") as mock_engine:
            with patch("src.database.connection.Base") as mock_base:
                mock_inspector = MagicMock()
                mock_inspect.return_value = mock_inspector

                # Setup mock tables
                mock_table1 = MagicMock()
                mock_table1.name = "table1"
                mock_table2 = MagicMock()
                mock_table2.name = "table2"
                mock_base.metadata.tables.values.return_value = [
                    mock_table1,
                    mock_table2,
                ]

                # table1 exists, table2 does not
                mock_inspector.has_table.side_effect = lambda name: name == "table1"

                create_db_and_tables()

                mock_table1.create.assert_not_called()
                mock_table2.create.assert_called_once_with(mock_engine)
