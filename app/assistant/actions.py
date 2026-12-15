"""Write actions waiting for the user's explicit confirmation.

The LLM can only *propose* a write. A proposal is checked against the backend, stored as a
:class:`PendingAction`, and shown with Confirm / Discard buttons. Only the conversation engine runs it,
and only when the very next message is the Confirm button. The idempotency key is fixed at proposal
time, so a repeated confirmation (reconnect, double click) replays instead of booking twice.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.labmango.client import LabMangoClient
from app.labmango.models import Booking

from .clock import Clock

CONFIRM = "Confirm"
DISCARD = "Discard"
EDIT = "Change details"
CONFIRMATION_CHOICES = [CONFIRM, EDIT, DISCARD]


class PendingAction(BaseModel):
    kind: Literal["create", "update", "cancel"]
    summary: str
    booking_id: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str = Field(default_factory=lambda: str(uuid.uuid4()))


def _when(value: Any) -> Any:
    return datetime.fromisoformat(value) if isinstance(value, str) else value


async def execute(action: PendingAction, client: LabMangoClient) -> Booking:
    """Run a confirmed action. Raises :class:`~app.labmango.ApiError` if the backend refuses it."""
    p = action.payload
    if action.kind == "create":
        return await client.create_booking(
            bench_id=p["bench_id"],
            starts_at=_when(p["starts_at"]),
            ends_at=_when(p["ends_at"]),
            project_id=p["project_id"],
            reason=p["reason"],
            idempotency_key=action.idempotency_key,
        )
    assert action.booking_id is not None
    if action.kind == "update":
        changes = {
            k: _when(v) if k in ("starts_at", "ends_at") else v for k, v in p.items()
        }
        return await client.update_booking(
            action.booking_id, changes, idempotency_key=action.idempotency_key
        )
    return await client.cancel_booking(
        action.booking_id,
        reason=p.get("reason"),
        idempotency_key=action.idempotency_key,
    )


def describe_result(action: PendingAction, booking: Booking, clock: Clock) -> str:
    span = clock.span(booking.starts_at, booking.ends_at)
    if action.kind == "cancel":
        return f"Booking {booking.booking_code} ({booking.bench.name}, {span}) is cancelled."
    head = "Booked" if action.kind == "create" else "Updated"
    lines = [
        f"{head}: {booking.bench.name}, {span}.",
        f"Booking code: {booking.booking_code}",
    ]
    if booking.project:
        lines.append(f"Project: {booking.project.name}")
    if booking.approval_status.value == "pending":
        lines.append(
            "It needs approval from a lab coordinator; you will be notified of the decision."
        )
    return "\n".join(lines)
