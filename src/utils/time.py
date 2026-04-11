from datetime import datetime
from zoneinfo import ZoneInfo


class TimeUtils:
    @staticmethod
    def get_current_time() -> datetime:
        return datetime.now(ZoneInfo("UTC"))

    @staticmethod
    def get_current_time_str() -> str:
        return TimeUtils.get_current_time().isoformat()

    @staticmethod
    def get_current_time_str_with_tz() -> str:
        return TimeUtils.get_current_time().isoformat()

    @staticmethod
    def get_local_time_tz() -> datetime:
        return datetime.now(ZoneInfo("localtime"))

    @staticmethod
    def get_local_time_str() -> str:
        return TimeUtils.get_local_time_tz().isoformat()
