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
    effective_permissions: dict[str, list[Choice]] | None = None

    @property
    def name(self) -> str:
        return self.display_name or self.username

    @property
    def lab_permissions(self) -> frozenset[str] | None:
        """Codes such as ``lab_operations.manage``; None when the backend did not report them."""
        if self.effective_permissions is None:
            return None
        return frozenset(p.value for p in self.effective_permissions.get("labs", []))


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


# Equipment inventory (lab operators: coordinators and administrators) -------------


class EquipmentPlacement(_Model):
    target_type: Choice | None = None
    bench: NamedRef | None = None
    station: NamedRef | None = None
    room: NamedRef | None = None
    location_note: str = ""
    storage_compartment: str = ""
    rack_unit: int | None = None
    rack_face: str = ""
    placed_at: datetime | None = None


class EquipmentLoan(_Model):
    borrower: UserRef | None = None
    borrower_name: str = ""
    purpose: str = ""
    handed_over_at: datetime | None = None
    due_at: datetime | None = None
    is_overdue: bool = False
    returned_at: datetime | None = None


class EquipmentComputingProfile(_Model):
    hostname: str = ""
    ip_address: str | None = None
    os_name: str = ""


class Equipment(_Model):
    id: int
    sku: str = ""
    name: str = ""
    category: NamedRef | None = None
    kind: NamedRef | None = None
    type: NamedRef | None = None
    manufacturer: NamedRef | None = None
    product_model: NamedRef | None = None
    serial_number: str = ""
    log_label: str = ""
    owner: UserRef | None = None
    department: NamedRef | None = None
    group: NamedRef | None = None
    placement: EquipmentPlacement | None = None
    loan: EquipmentLoan | None = None
    firmware_version: str = ""
    warranty_end_date: date | None = None
    is_calibration_required: bool = False
    last_calibrated_at: datetime | None = None
    next_calibration_due_at: datetime | None = None
    is_calibration_overdue: bool = False
    replacement_date: date | None = None
    display_status: Choice | None = None
    lifecycle_state: Choice
    condition: Choice
    computing: EquipmentComputingProfile | None = None


class EquipmentPage(_Model):
    items: list[Equipment]
    count: int


class FacetCount(_Model):
    """One value of a dimension and how many units have it; ``value`` is None for "not set"."""

    value: NamedRef | None = None
    equipment_count: int


class SpecDefinition(_Model):
    """A specification product models can have, e.g. Bandwidth in MHz."""

    id: int
    name: str
    unit: str = ""
    value_type: Choice


class SpecResult(_Model):
    name: str
    status: Choice  # matched, missed, or unknown (not recorded for this product model)
    actual: str | None = None


class EquipmentMatch(_Model):
    equipment: NamedRef
    product_model: NamedRef | None = None
    score: float
    is_full_match: bool
    requirements: list[SpecResult] = Field(default_factory=list)
    location: str = ""
    condition: Choice | None = None
    is_on_loan: bool = False


class EquipmentMatchResult(_Model):
    is_truncated: bool
    matches: list[EquipmentMatch]


class StatusCount(_Model):
    status: Choice
    resource_count: int


class EquipmentStatusSummary(_Model):
    total_count: int
    unknown_status_count: int = 0
    statuses: list[StatusCount] = Field(default_factory=list)


# Bench setup candidates (lab operators) ---------------------------------------------


class CandidateRestingPlace(_Model):
    station: NamedRef | None = None
    room: NamedRef | None = None
    location_note: str = ""


class CandidateWarning(_Model):
    code: str
    message: str


class BenchEquipmentCandidate(_Model):
    """A unit the backend would assign to the bench now (``GET /labs/benches/{id}/equipment-candidates``)."""

    id: int
    sku: str = ""
    name: str = ""
    category: NamedRef | None = None
    kind: NamedRef | None = None
    type: NamedRef | None = None
    manufacturer: NamedRef | None = None
    product_model: NamedRef | None = None
    serial_number: str = ""
    display_status: Choice | None = None
    proximity: Choice
    resting_place: CandidateRestingPlace | None = None
    reservation_starts_at: datetime | None = None
    warnings: list[CandidateWarning] = Field(default_factory=list)


class BenchEquipmentCandidatePage(_Model):
    items: list[BenchEquipmentCandidate]
    count: int


# Bench setup templates (lab operators) ----------------------------------------------


class SetupTemplateItem(_Model):
    id: int
    label: str = ""
    quantity: int
    is_optional: bool = False
    criteria: str = ""


class SetupTemplate(_Model):
    id: int
    name: str
    description: str = ""
    bench_type: NamedRef | None = None
    is_active: bool = True
    items: list[SetupTemplateItem] = Field(default_factory=list)


class SetupUnit(_Model):
    id: int
    sku: str = ""
    name: str = ""


class SetupLineCheck(_Model):
    item: SetupTemplateItem
    status: str
    missing: int
    on_bench: list[SetupUnit] = Field(default_factory=list)
    ready: list[BenchEquipmentCandidate] = Field(default_factory=list)
    ready_count: int = 0
    with_problems: list[BenchEquipmentCandidate] = Field(default_factory=list)
    with_problems_count: int = 0


class SetupCheck(_Model):
    template: NamedRef
    bench: NamedRef | None = None
    is_ready: bool
    lines: list[SetupLineCheck]
