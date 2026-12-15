"""Plain-language views of a resource's status, built from the operational dashboard.

A bench has four separate states, and they are never merged into one value:

* lifecycle (planned, in service, retired): whether the bench is part of the lab at all;
* condition (operational, in maintenance, out of service): whether it works;
* booking: whether someone holds it right now;
* computer activity (free, active, inactive, offline, maintaining): what its computer reports live.

Other people's identities are never passed to the model: a booking or a session is either the user's own or
"someone else's".
"""

from __future__ import annotations

from typing import Any

from app.labmango.models import (
    DashboardBench,
    DashboardBenchDetail,
    DashboardBooking,
    DashboardComputing,
    EquipmentRef,
)

from .clock import Clock

ACTIVITY_TEXT = {
    "free": "on and free (nobody signed in)",
    "active": "in use (a session is open)",
    "inactive": "inactive",
    "offline": "offline (not reporting)",
    "maintaining": "under maintenance",
}
# Activity values a person can still sit down at the bench with.
USABLE_ACTIVITY = frozenset({"free", "inactive", "offline"})
ACTIVE_BOOKING_STATUSES = frozenset({"reserved", "in_progress"})
MAX_EQUIPMENT_LISTED = 30
MAX_UPCOMING_LISTED = 10


def _ref(item: EquipmentRef) -> str:
    if item.name and item.sku and item.sku != item.name:
        return f"{item.name} ({item.sku})"
    return item.name or item.sku or f"#{item.id}"


def where(bench: DashboardBench) -> str | None:
    loc = bench.location
    if loc is None:
        return None
    parts = [ref.name for ref in (loc.building, loc.room, loc.station) if ref]
    if loc.slot_label:
        parts.append(f"slot {loc.slot_label}")
    return " / ".join(parts) or None


def computer_view(
    computing: DashboardComputing | None, clock: Clock
) -> dict[str, Any] | None:
    if computing is None:
        return None
    status = computing.activity_status
    view: dict[str, Any] = {
        "name": computing.name or computing.sku or f"#{computing.id}",
        "status": status,
        "status_text": ACTIVITY_TEXT.get(status, status),
    }
    if computing.status_started_at:
        view["since"] = clock.moment(computing.status_started_at)
    if computing.last_agent_report_at:
        view["last_report"] = clock.moment(computing.last_agent_report_at)
    if computing.is_stale:
        view["report_is_stale"] = True
    return view


def _is_yours(booking: DashboardBooking, user_id: int) -> bool | None:
    """True or False when the backend says whose booking it is; None when it does not."""
    return None if booking.user is None else booking.user.id == user_id


def booking_view(
    booking: DashboardBooking, clock: Clock, user_id: int
) -> dict[str, Any]:
    is_yours = _is_yours(booking, user_id)
    view: dict[str, Any] = {
        "when": clock.span(booking.starts_at, booking.ends_at),
        "until": clock.moment(booking.ends_at),
        "status": booking.status,
        "yours": is_yours,
    }
    # Codes identify bookings; only the user's own are shown.
    if is_yours:
        view["code"] = booking.booking_code
    return view


def status_view(bench: DashboardBench, clock: Clock, user_id: int) -> dict[str, Any]:
    """The bench's separate states plus one summary sentence for the model to relay."""
    lifecycle = bench.lifecycle_status.value
    condition = bench.condition.value
    booking = bench.current_booking
    if booking is not None and booking.status not in ACTIVE_BOOKING_STATUSES:
        booking = None
    computer = computer_view(bench.computing, clock)
    activity = bench.computing.activity_status if bench.computing else None

    notes: list[str] = []
    if lifecycle != "in_service":
        notes.append(f"Not in service ({bench.lifecycle_status.label.lower()}).")
    if condition == "out_of_service":
        notes.append("Out of service.")
    elif condition == "in_maintenance" or activity == "maintaining":
        notes.append("Under maintenance.")
    if booking is not None:
        whose = {True: " by you", False: " by someone else", None: ""}[
            _is_yours(booking, user_id)
        ]
        notes.append(f"Booked{whose} until {clock.moment(booking.ends_at)}.")
    else:
        notes.append("Not booked right now.")
    if computer is not None:
        line = f"Computer {computer['name']} is {computer['status_text']}"
        if "since" in computer and activity in {"offline", "inactive"}:
            line += f" since {computer['since']}"
        if computer.get("report_is_stale"):
            line += "; its last report is out of date"
        notes.append(line + ".")

    free_now = (
        lifecycle == "in_service"
        and condition == "operational"
        and booking is None
        and (activity is None or activity in USABLE_ACTIVITY)
    )
    return {
        "bench_id": bench.id,
        "bench": bench.name,
        "sku": bench.sku or None,
        "location": where(bench),
        "type": bench.bench_type.name if bench.bench_type else None,
        "lifecycle": bench.lifecycle_status.label,
        "condition": bench.condition.label,
        "current_booking": booking_view(booking, clock, user_id) if booking else None,
        "computer": computer,
        "free_right_now": free_now,
        "favorite": bench.is_favorite,
        "summary": " ".join(notes),
    }


def detail_view(
    bench: DashboardBenchDetail, clock: Clock, user_id: int
) -> dict[str, Any]:
    view = status_view(bench, clock, user_id)
    equipment: list[dict[str, Any]] = []
    for group in bench.equipment_by_category:
        for item in group.equipment:
            entry: dict[str, Any] = {
                "name": _ref(EquipmentRef(id=item.id, sku=item.sku, name=item.name)),
                "category": group.name,
            }
            if item.role:
                entry["role"] = item.role
            if item.computing_activity:
                status = item.computing_activity.status
                entry["activity"] = ACTIVITY_TEXT.get(status, status)
                if item.computing_activity.is_stale:
                    entry["report_is_stale"] = True
            if item.licenses:
                entry["licenses"] = [_ref(lic) for lic in item.licenses]
            equipment.append(entry)
    view.update(
        {
            "description": bench.description or None,
            "documentation_url": bench.documentation_url or None,
            "criticality": bench.criticality or None,
            "group": bench.bench_group.name if bench.bench_group else None,
            "equipment": equipment[:MAX_EQUIPMENT_LISTED],
            "more_equipment_not_shown": len(equipment) > MAX_EQUIPMENT_LISTED,
            "licenses": [_ref(lic) for lic in bench.licenses],
            "samples": [_ref(s) for s in bench.samples],
            "upcoming_bookings": [
                clock.span(b.starts_at, b.ends_at)
                for b in bench.upcoming_bookings[:MAX_UPCOMING_LISTED]
            ],
        }
    )
    return view


def matches_equipment(bench: DashboardBench, text: str) -> bool:
    """Whether ``text`` names the bench's computer, samples or licenses (the backend search does not)."""
    needle = _normalize(text)
    if not needle:
        return False
    refs: list[EquipmentRef] = [*bench.samples, *bench.licenses]
    if bench.computing:
        refs.append(
            EquipmentRef(
                id=bench.computing.id,
                sku=bench.computing.sku,
                name=bench.computing.name,
            )
        )
    return any(
        needle in _normalize(value)
        for ref in refs
        for value in (ref.name, ref.sku)
        if value
    )


def _normalize(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())
