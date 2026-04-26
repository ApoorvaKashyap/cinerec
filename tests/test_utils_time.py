"""Tests for the TimeUtils utility class in src.utils.time."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from src.utils.time import TimeUtils


class TestTimeUtils:
    """Tests for the TimeUtils static utility methods."""

    def test_get_current_time_returns_datetime(self):
        """get_current_time() should return a datetime object."""
        result = TimeUtils.get_current_time()
        assert isinstance(result, datetime)

    def test_get_current_time_is_timezone_aware(self):
        """get_current_time() should return a timezone-aware datetime."""
        result = TimeUtils.get_current_time()
        assert result.tzinfo is not None

    def test_get_current_time_is_utc(self):
        """get_current_time() should return UTC time."""
        result = TimeUtils.get_current_time()
        # UTC offset should be zero
        assert result.utcoffset().total_seconds() == 0

    def test_get_current_time_str_returns_string(self):
        """get_current_time_str() should return a string."""
        result = TimeUtils.get_current_time_str()
        assert isinstance(result, str)

    def test_get_current_time_str_is_valid_iso_format(self):
        """get_current_time_str() should return a valid ISO 8601 string."""
        result = TimeUtils.get_current_time_str()
        # Should parse without error
        parsed = datetime.fromisoformat(result)
        assert isinstance(parsed, datetime)

    def test_get_local_time_tz_is_timezone_aware(self):
        """get_local_time_tz() should return a timezone-aware datetime."""
        try:
            ZoneInfo("localtime")
        except (ZoneInfoNotFoundError, KeyError):
            pytest.skip(
                "'localtime' zone not available on this system (tzdata missing)"
            )
        result = TimeUtils.get_local_time_tz()
        assert result.tzinfo is not None

    def test_get_local_time_str_returns_string(self):
        """get_local_time_str() should return a string."""
        try:
            ZoneInfo("localtime")
        except (ZoneInfoNotFoundError, KeyError):
            pytest.skip(
                "'localtime' zone not available on this system (tzdata missing)"
            )
        result = TimeUtils.get_local_time_str()
        assert isinstance(result, str)

    def test_get_local_time_str_is_valid_iso_format(self):
        """get_local_time_str() should return a valid ISO 8601 string."""
        try:
            ZoneInfo("localtime")
        except (ZoneInfoNotFoundError, KeyError):
            pytest.skip(
                "'localtime' zone not available on this system (tzdata missing)"
            )
        result = TimeUtils.get_local_time_str()
        parsed = datetime.fromisoformat(result)
        assert isinstance(parsed, datetime)

    def test_current_time_is_recent(self):
        """get_current_time() should return a time very close to now."""
        before = datetime.now(UTC)
        result = TimeUtils.get_current_time()
        after = datetime.now(UTC)
        assert before <= result <= after
