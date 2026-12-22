"""Plain views of equipment units for lab coordinators' quick inventory questions.

The backend's equipment endpoints are for lab operators (coordinators and administrators); for anyone else
they answer 403, which the tools turn into an explanation.

An equipment unit has separate states, kept apart here: lifecycle (planned, in service, transferred out,
retired, lost), condition (operational, in maintenance, out of service), and the backend's one computed
``display_status`` label (available, in use, borrowed, maintenance, broken, calibration overdue, ...).
"""

from __future__ import annotations

from typing import Any, Literal

from app.labmango.models import BenchEquipmentCandidate, Equipment, EquipmentPlacement

from .clock import Clock

EquipmentStatus = Literal[
    "available",
    "in_use",
    "borrowed",
    "maintenance",
    "broken",
    "calibration_overdue",
    "on_order",
    "transferred",
    "retired",
    "lost",
]
EQUIPMENT_STATUSES: tuple[str, ...] = EquipmentStatus.__args__  # type: ignore[attr-defined]

GroupBy = Literal[
    "status",
    "category",
    "kind",
    "type",
    "manufacturer",
    "product_model",
    "department",
    "group",
]
# Facet dimension names of GET /labs/equipment/facets.
FACET_DIMENSIONS = {
    "category": "category_id",
    "kind": "kind_id",
    "type": "type_id",
    "manufacturer": "manufacturer_id",
    "product_model": "product_model_id",
    "department": "department_id",
    "group": "group_id",
}


def location_text(placement: EquipmentPlacement | None) -> str:
    if placement is None:
        return "No location recorded."
    parts: list[str] = []
    if placement.bench:
        parts.append(f"on bench {placement.bench.name}")
    elif placement.station:
        parts.append(f"at station {placement.station.name}")
    elif placement.room:
        parts.append(f"in room {placement.room.name}")
    if placement.storage_compartment:
        parts.append(f"compartment {placement.storage_compartment}")
    if placement.rack_unit is not None:
        face = f" ({placement.rack_face})" if placement.rack_face else ""
        parts.append(f"rack unit U{placement.rack_unit}{face}")
    if placement.location_note:
        parts.append(placement.location_note)
    return ", ".join(parts) or "No location recorded."


def equipment_view(item: Equipment, clock: Clock) -> dict[str, Any]:
    view: dict[str, Any] = {
        "equipment_id": item.id,
        "name": item.name or item.sku,
        "sku": item.sku or None,
        "category": item.category.name if item.category else None,
        "kind": item.kind.name if item.kind else None,
        "type": item.type.name if item.type else None,
        "manufacturer": item.manufacturer.name if item.manufacturer else None,
        "product_model": item.product_model.name if item.product_model else None,
        "serial_number": item.serial_number or None,
        "status": item.display_status.label if item.display_status else None,
        "lifecycle": item.lifecycle_state.label,
        "condition": item.condition.label,
        "location": location_text(item.placement),
    }
    if item.log_label:
        view["old_label"] = item.log_label
    if item.owner:
        view["owner"] = item.owner.display_name or item.owner.username
    if item.department:
        view["department"] = item.department.name
    if item.group:
        view["group"] = item.group.name
    loan = item.loan
    if loan is not None and loan.returned_at is None:
        holder = loan.borrower_name or (
            (loan.borrower.display_name or loan.borrower.username)
            if loan.borrower
            else ""
        )
        view["loan"] = {
            "borrower": holder or None,
            "due": clock.moment(loan.due_at) if loan.due_at else None,
            "overdue": loan.is_overdue,
            "purpose": loan.purpose or None,
        }
    if item.is_calibration_required:
        view["calibration"] = {
            "last": clock.moment(item.last_calibrated_at)
            if item.last_calibrated_at
            else None,
            "next_due": clock.moment(item.next_calibration_due_at)
            if item.next_calibration_due_at
            else None,
            "overdue": item.is_calibration_overdue,
        }
    if item.warranty_end_date:
        view["warranty_until"] = item.warranty_end_date.isoformat()
    if item.replacement_date:
        view["replace_by"] = item.replacement_date.isoformat()
    if item.firmware_version:
        view["firmware"] = item.firmware_version
    if item.computing:
        view["computer"] = {
            "hostname": item.computing.hostname or None,
            "ip_address": item.computing.ip_address,
            "os": item.computing.os_name or None,
        }
    return view


PROXIMITY_TEXT = {
    "same_station": "at this bench's station",
    "same_room": "in this bench's room",
    "elsewhere": "elsewhere",
    "unknown": "no recorded place",
}


def candidate_view(item: BenchEquipmentCandidate, clock: Clock) -> dict[str, Any]:
    place = item.resting_place
    where_parts: list[str] = []
    if place is not None:
        if place.station:
            where_parts.append(f"station {place.station.name}")
        if place.room:
            where_parts.append(f"room {place.room.name}")
        if place.location_note:
            where_parts.append(place.location_note)
    view: dict[str, Any] = {
        "equipment_id": item.id,
        "name": item.name or item.sku,
        "sku": item.sku or None,
        "kind": item.kind.name if item.kind else None,
        "product_model": item.product_model.name if item.product_model else None,
        "manufacturer": item.manufacturer.name if item.manufacturer else None,
        "serial_number": item.serial_number or None,
        "nearness": PROXIMITY_TEXT.get(item.proximity.value, item.proximity.label),
        "now_at": ", ".join(where_parts) or None,
    }
    if item.warnings:
        view["warnings"] = [w.message for w in item.warnings]
    if item.reservation_starts_at:
        view["reserved_from"] = clock.moment(item.reservation_starts_at)
    return view
