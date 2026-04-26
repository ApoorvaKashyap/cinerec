"""Time and date utility functions.

This module provides a TimeUtils class with static methods for
retrieving consistent UTC and local timestamps.
"""

from datetime import datetime
from zoneinfo import ZoneInfo


class TimeUtils:
    """Utility class for standardizing time retrieval across the application."""

    @staticmethod
    def get_current_time() -> datetime:
        """Gets the current time in UTC.

        Returns:
            datetime: A timezone-aware datetime object representing the current UTC time.
        """
        return datetime.now(ZoneInfo("UTC"))

    @staticmethod
    def get_current_time_str() -> str:
        """Gets the current UTC time as an ISO-formatted string.

        Returns:
            str: The ISO 8601 formatted string of the current UTC time.
        """
        return TimeUtils.get_current_time().isoformat()

    @staticmethod
    def get_current_time_str_with_tz() -> str:
        """Gets the current UTC time with timezone info as an ISO string.

        Returns:
            str: The ISO 8601 formatted string.
        """
        return TimeUtils.get_current_time().isoformat()

    @staticmethod
    def get_local_time_tz() -> datetime:
        """Gets the current time in the local timezone.

        Returns:
            datetime: A timezone-aware datetime object representing the local time.
        """
        return datetime.now(ZoneInfo("localtime"))

    @staticmethod
    def get_local_time_str() -> str:
        """Gets the current local time as an ISO-formatted string.

        Returns:
            str: The ISO 8601 formatted string of the local time.
        """
        return TimeUtils.get_local_time_tz().isoformat()
