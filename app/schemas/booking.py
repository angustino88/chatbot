from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from pydantic import BaseModel, computed_field, field_validator


class FreeSlotQuery(BaseModel):
    """Request model for querying free time slots."""

    lab_id: int
    start: datetime
    end: datetime

    @field_validator("start", "end")
    @classmethod
    def normalize_dates(cls, v: datetime) -> datetime:
        """Strip timezone for consistent comparison."""
        return v.replace(tzinfo=None)


class NearestSlotQuery(BaseModel):
    """Request model for finding nearest available time slots."""

    lab_id: int
    requested_start: datetime
    requested_end: datetime
    search_days: int = 7
    max_results: int = 3

    @field_validator("requested_start", "requested_end")
    @classmethod
    def normalize_dates(cls, v: datetime) -> datetime:
        """Strip timezone for consistent comparison."""
        return v.replace(tzinfo=None)

    @computed_field
    @property
    def duration(self) -> timedelta:
        """Calculate the requested booking duration."""
        return self.requested_end - self.requested_start


class BookingRequest(BaseModel):
    lab_id: int
    lab_project: int
    booking_reason: str
    from_date_time: datetime
    to_date_time: datetime

    @field_validator("from_date_time", "to_date_time")
    @classmethod
    def normalize_dates(cls, v: datetime) -> datetime:
        """Strip timezone and microseconds for API compatibility."""
        return v.replace(tzinfo=None, microsecond=0)


class BookingUpdateRequest(BaseModel):
    lab_id: Optional[int] = None
    lab_project: Optional[int] = None
    booking_reason: Optional[str] = None
    from_date_time: Optional[datetime] = None
    to_date_time: Optional[datetime] = None

    @field_validator("from_date_time", "to_date_time", mode="before")
    @classmethod
    def normalize_dates(cls, v: Optional[datetime]) -> Optional[datetime]:
        """Strip timezone and microseconds for API compatibility."""
        if v is None:
            return v
        return v.replace(tzinfo=None, microsecond=0)


class AvailabilityCheckRequest(BaseModel):
    lab_id: int
    start: datetime
    end: datetime

    @field_validator("start", "end")
    @classmethod
    def normalize_dates(cls, v: datetime) -> datetime:
        """Strip timezone for consistent comparison."""
        return v.replace(tzinfo=None)


class BookingResult(BaseModel):
    """Result of a successful booking creation."""

    id: int
    lab: Optional[Dict[str, Any]] = None  # API returns lab as object
    lab_project: Dict[
        str, Any
    ]  # API returns lab_project as object with id and project_name
    from_date_time: datetime
    to_date_time: datetime
    booking_reason: str

    @property
    def lab_id(self) -> Optional[int]:
        """Extract lab_id from lab object if present."""
        if self.lab and isinstance(self.lab, dict):
            return self.lab.get("id")
        return None

    @property
    def project_id(self) -> Optional[int]:
        """Extract project_id from lab_project object."""
        return self.lab_project.get("id")

    @property
    def project_name(self) -> str:
        """Extract project_name from lab_project object."""
        return self.lab_project.get("project_name", "")


class UserBookingItem(BaseModel):
    """A booking entry from the current user's booking list."""

    id: int
    creator: Dict[str, Any]
    lab_information: Optional[Dict[str, Any]] = None
    computer: Optional[Dict[str, Any]] = None
    lab_project: Dict[str, Any]
    from_date_time: datetime
    to_date_time: datetime
    status: str
    booking_reason: str
    booking_code: str

    @field_validator("from_date_time", "to_date_time", mode="before")
    @classmethod
    def strip_timezone(cls, v: datetime) -> datetime:
        if isinstance(v, str):
            v = datetime.fromisoformat(v)
        return v.replace(tzinfo=None)

    @property
    def lab_id(self) -> Optional[int]:
        if self.lab_information:
            return self.lab_information.get("id")
        return None

    @property
    def lab_name(self) -> Optional[str]:
        if self.lab_information:
            return self.lab_information.get("lab_name")
        return None

    @property
    def computer_name(self) -> Optional[str]:
        """Return the user-facing computer name (e.g. 'DEMO-C-00969')."""
        if self.computer:
            return self.computer.get("computer_name")
        return None

    @property
    def project_id(self) -> Optional[int]:
        return self.lab_project.get("id")

    @property
    def project_name(self) -> str:
        return self.lab_project.get("project_name", "")

    @property
    def creator_id(self) -> Optional[int]:
        return self.creator.get("id")
