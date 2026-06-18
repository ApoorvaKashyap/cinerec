"""Tests for database ingestion."""

import os
import tempfile
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile


@pytest.fixture
def anyio_backend():
    return "asyncio"


from src.database.ingestion import convert_to_parquet


@pytest.mark.anyio
async def test_convert_to_parquet(tmp_path):
    # Create a real temporary file for polars to read
    csv_content = b"id,title,overview,release_date,popularity\n1,Movie 1,Overview 1,2020-01-01,100\n2,Movie 2,,2020-01-01,50\n"

    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(csv_content)
        temp_csv_path = f.name

    try:
        mock_file = MagicMock(spec=UploadFile)
        # scan_csv can read from a physical file path or a real file object.
        # It's safest to just open it again or pass the file object
        f_open = open(temp_csv_path, "rb")
        mock_file.file = f_open

        async def mock_seek(offset):
            mock_file.file.seek(offset)

        mock_file.seek = mock_seek

        output_path = tmp_path / "test.parquet"

        res = await convert_to_parquet(file=mock_file, output_path=str(output_path))
        f_open.close()

        assert res == 1
        assert output_path.exists()

        # Check that it filtered the row without overview
        import polars as pl

        df = pl.read_parquet(str(output_path))
        assert len(df) == 1
        assert df["id"][0] == 1
    finally:
        os.remove(temp_csv_path)


@pytest.mark.anyio
async def test_convert_to_parquet_exception():
    mock_file = MagicMock(spec=UploadFile)

    async def mock_seek(offset):
        raise Exception("Test exception")

    mock_file.seek = mock_seek

    res = await convert_to_parquet(file=mock_file, output_path="dummy.parquet")
    assert res == 0
