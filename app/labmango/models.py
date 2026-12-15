"""Response shapes of the LabMango API that the assistant reads.

Tolerant reader: unknown fields are ignored, so additive backend changes do not break the chatbot.
Field names follow the backend's OpenAPI schema (``openapi/labs-bench-bookings.yml`` and friends).
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class Choice(_Model):
    """An enum value as the API returns it: ``{"value", "label"}`` (ENU-1)."""

    value: str
    label: str


class NamedRef(_Model):
    id: int
    name: str


class UserRef(_Model):
    id: int
    username: str
    display_name: str = ""


class CurrentUser(_Model):
    id: int
    username: str
    display_name: str = ""
    effective_roles: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.display_name or self.username


# Bookings ---------------------------------------------------------------------

ACTIVE_BOOKING_STATUSES = frozenset({"reserved", "in_progress"})


class Booking(_Model):
    id: int
    booking_code: str
    creator: UserRef | None = None
    bench: NamedRef
    starts_at: datetime
    ends_at: datetime
    completed_at: datetime | None = None
    status: Choice
    approval_status: Choice
    project: NamedRef | None = None
    reason: str = ""

    @property
    def is_active(self) -> bool:
        return self.status.value in ACTIVE_BOOKING_STATUSES


class BookingPage(_Model):
    items: list[Booking]
    count: int


class SlotWatchPolicy(_Model):
    is_enabled: bool = False
    lead_minutes: int = 0
    max_active: int = 0


class BookingPolicy(_Model):
    """The caller's own booking rules (``GET /labs/bench-bookings/policy``)."""

    time_zone: str
    min_duration_minutes: int
    start_grace_minutes: int
    approval_required_above_minutes: int
    max_horizon_days: int | None = None
    is_computing_required: bool = False
    can_book_during_operator_downtime: bool = False
    can_manage_others_bookings: bool = False
    can_approve: bool = False
    slot_watch: SlotWatchPolicy = Field(default_factory=SlotWatchPolicy)


# Availability -----------------------------------------------------------------


class Period(_Model):
    starts_at: datetime
    ends_at: datetime


class BusyPeriod(Period):
    reason: Choice


class BenchAvailability(_Model):
    bench: NamedRef
    station: NamedRef | None = None
    room: NamedRef | None = None
    type: NamedRef | None = None
    has_computing: bool = False
    is_fully_free: bool = False
    is_favorite: bool = False
    next_free_at: datetime | None = None
    free_periods: list[Period] = Field(default_factory=list)
    busy_periods: list[BusyPeriod] = Field(default_factory=list)


class AvailabilityResult(_Model):
    window_starts_at: datetime
    window_ends_at: datetime
    is_truncated: bool = False
    benches: list[BenchAvailability] = Field(default_factory=list)


# Booking check (preview) ------------------------------------------------------


class BookingProblem(_Model):
    code: str
    field: str | None = None
    message: str


class BookingAlternative(_Model):
    bench: NamedRef
    starts_at: datetime
    ends_at: datetime


class BookingCheckResult(_Model):
    starts_at: datetime
    ends_at: datetime
    is_bookable: bool
    approval_status: Choice | None = None
    problems: list[BookingProblem] = Field(default_factory=list)
    alternatives: list[BookingAlternative] = Field(default_factory=list)


class BookingCheck(_Model):
    results: list[BookingCheckResult]
    can_book_all: bool


# Reference data and dashboard ---------------------------------------------------


class ProjectOption(_Model):
    id: int
    name: str
    sku: str | None = None


class LabProject(_Model):
    id: int
    name: str
    code: str | None = None
    is_active: bool = True
    start_date: date | None = None
    end_date: date | None = None


class DashboardSummary(_Model):
    total_benches: int
    active_bookings_count: int
    favorited_benches_count: int = 0
    lifecycle_distribution: dict[str, int] = Field(default_factory=dict)
    condition_distribution: dict[str, int] = Field(default_factory=dict)
    activity_distribution: dict[str, int] = Field(default_factory=dict)
    utilization_rate: float = 0.0


# Resource status (operational dashboard) ------------------------------------------
#
# ``GET /labs/dashboard`` and ``GET /labs/dashboard/benches/{id}`` are readable by every Labs role. Lifecycle,
# condition, booking and live computer activity are separate states; they are kept apart here as well.


class DashboardLocation(_Model):
    station: NamedRef | None = None
    room: NamedRef | None = None
    building: NamedRef | None = None
    slot_label: str | None = None


class DashboardBooking(_Model):
    id: int
    booking_code: str
    starts_at: datetime
    ends_at: datetime
    status: str
    user: UserRef | None = None


class DashboardComputing(_Model):
    id: int
    sku: str = ""
    name: str = ""
    activity_status: str
    status_started_at: datetime | None = None
    last_agent_report_at: datetime | None = None
    is_stale: bool | None = None


class EquipmentRef(_Model):
    id: int
    sku: str = ""
    name: str = ""


class DashboardEquipmentActivity(_Model):
    status: str
    last_agent_report_at: datetime | None = None
    is_stale: bool | None = None


class DashboardEquipmentItem(_Model):
    id: int
    sku: str = ""
    name: str = ""
    role: str = ""
    computing_activity: DashboardEquipmentActivity | None = None
    licenses: list[EquipmentRef] = Field(default_factory=list)


class DashboardEquipmentGroup(_Model):
    id: int | None = None
    name: str
    equipment: list[DashboardEquipmentItem] = Field(default_factory=list)


class DashboardBench(_Model):
    id: int
    sku: str = ""
    name: str
    lifecycle_status: Choice
    condition: Choice
    bench_group: NamedRef | None = None
    bench_type: NamedRef | None = None
    location: DashboardLocation | None = None
    is_favorite: bool = False
    current_booking: DashboardBooking | None = None
    computing: DashboardComputing | None = None
    samples: list[EquipmentRef] = Field(default_factory=list)
    licenses: list[EquipmentRef] = Field(default_factory=list)
    assigned_equipment_count: int = 0


class DashboardBenchDetail(DashboardBench):
    description: str = ""
    documentation_url: str = ""
    criticality: str = ""
    equipment_by_category: list[DashboardEquipmentGroup] = Field(default_factory=list)
    upcoming_bookings: list[DashboardBooking] = Field(default_factory=list)


class DashboardBenchPage(_Model):
    items: list[DashboardBench]
    count: int
