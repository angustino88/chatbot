"""BookingCancelHandler — conversational handler for cancelling an existing lab booking.

Ports the logic from:
  ListBookingsNode (selecting phase)
  CancelConfirmNode (confirming phase)

Phase transitions (state.phase):
  selecting   ──(booking matched)──────────────► confirming  (returns confirmation prompt)
  confirming  ──(yes)─────────────────────────► [complete]
  confirming  ──(no: "keep it")───────────────► [complete]  (booking kept)
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessagesTypeAdapter

from app.capabilities.base import HandlerContext, HandlerResult
from app.capabilities.booking.confirm_utils import (
    CANCEL_CONFIRM_CHOICES,
    parse_confirmation,
)
from app.capabilities.booking.state import BookingCancelState
from app.capabilities.booking.utils.format_booking import format_booking_choice
from app.capabilities.booking.utils.select_booking import match_booking_selection
from app.schemas import UserBookingItem

logger = logging.getLogger(__name__)
_BOOKING_CODE_RE = re.compile(r"\bBOOKING-[A-Za-z0-9]+\b", re.IGNORECASE)
_REFERENTIAL_PHRASES = frozenset(
    {"above", "that", "this", "it", "previous", "last", "the one", "same"}
)


def _is_referential_phrase(message: str) -> bool:
    """Return True when the message refers to a previously discussed booking.

    Word-boundary match — a plain substring test made "edit" / "with" / "submit"
    count as "it" and silently picked the last booking.
    """
    lower = message.lower()
    return any(
        re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lower)
        for phrase in _REFERENTIAL_PHRASES
    )


class BookingCancelHandler:
    """Handles the cancel-an-existing-booking conversation flow."""

    capability = "booking.cancel"

    def initial_state(self) -> dict[str, Any]:
        return BookingCancelState().model_dump(mode="json")

    def welcome_messages(self) -> list[str] | None:
        return None

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        s = BookingCancelState.model_validate(state)
        h = ModelMessagesTypeAdapter.validate_python(history)

        match s.phase:
            case "selecting":
                return await self._select(message, s, h, ctx)
            case "confirming":
                return await self._confirm(message, s, h, ctx)
            case _:
                logger.error("Unknown phase '%s' in BookingCancelState", s.phase)
                s.phase = "selecting"
                return await self._select(message, s, h, ctx)

    # ------------------------------------------------------------------
    # Phase: selecting — fetch & match a booking
    # ------------------------------------------------------------------

    async def _select(
        self, message, state: BookingCancelState, history, ctx: HandlerContext
    ) -> HandlerResult:
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")

        # First visit: fetch bookings
        if state.user_future_bookings is None:
            await ctx.emitter.emit("Fetching your bookings…", node="cancel_list")
            try:
                all_bookings = await ctx.booking_service.get_user_bookings()
            except Exception as e:
                logger.error("Error fetching user bookings: %s", e, exc_info=True)
                return HandlerResult(
                    messages=[
                        "Sorry, I couldn't fetch your bookings right now. Please try again."
                    ],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            # TASK-023: Direct routing when a booking code is present in the message
            code_match = _BOOKING_CODE_RE.search(message)
            if code_match:
                code = code_match.group(0)
                matched = next(
                    (b for b in all_bookings if b.booking_code.lower() == code.lower()),
                    None,
                )
                if matched:
                    if matched.status == "available":
                        state.selected_booking_id = matched.id
                        state.original_lab_id = matched.lab_id
                        state.original_start = matched.from_date_time
                        state.original_end = matched.to_date_time
                        state.selected_label = format_booking_choice(matched)
                        state.phase = "confirming"
                        return HandlerResult(
                            messages=[self._build_confirmation_prompt(state)],
                            choices=CANCEL_CONFIRM_CHOICES,
                            updated_state=state.model_dump(mode="json"),
                            updated_history=serialized_h,
                        )
                    return HandlerResult(
                        messages=[
                            f"Booking {code} cannot be cancelled — its status is '{matched.status}'."
                        ],
                        is_complete=True,
                        updated_state=state.model_dump(mode="json"),
                        updated_history=serialized_h,
                    )
                # Code present but not found — show filtered list with error prefix
                cancellable = [b for b in all_bookings if b.status == "available"]
                if not cancellable:
                    return HandlerResult(
                        messages=[
                            f"I couldn't find booking {code} in your bookings, "
                            "and you have no bookings that can be cancelled right now."
                        ],
                        is_complete=True,
                        updated_state=state.model_dump(mode="json"),
                        updated_history=serialized_h,
                    )
                state.user_future_bookings = [
                    b.model_dump(mode="json") for b in cancellable
                ]
                choices = [format_booking_choice(b) for b in cancellable]
                return HandlerResult(
                    messages=[
                        f"I couldn't find booking {code} in your bookings. "
                        "Here are the ones you can cancel:"
                    ],
                    choices=choices,
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            # BUG-002: referential phrase + session-known last booking → skip list
            if ctx.last_booking_id and _is_referential_phrase(message):
                matched = next(
                    (b for b in all_bookings if b.id == ctx.last_booking_id), None
                )
                if matched:
                    if matched.status == "available":
                        state.selected_booking_id = matched.id
                        state.original_lab_id = matched.lab_id
                        state.original_start = matched.from_date_time
                        state.original_end = matched.to_date_time
                        state.selected_label = format_booking_choice(matched)
                        state.phase = "confirming"
                        return HandlerResult(
                            messages=[self._build_confirmation_prompt(state)],
                            choices=CANCEL_CONFIRM_CHOICES,
                            updated_state=state.model_dump(mode="json"),
                            updated_history=serialized_h,
                        )
                    return HandlerResult(
                        messages=[
                            f"Booking {matched.booking_code} cannot be cancelled "
                            f"— its status is '{matched.status}'."
                        ],
                        is_complete=True,
                        updated_state=state.model_dump(mode="json"),
                        updated_history=serialized_h,
                    )
                # last_booking_id no longer in fetched list — fall through to show list

            # TASK-021: Status filter — only 'available' bookings can be cancelled
            cancellable = [b for b in all_bookings if b.status == "available"]

            # Direct pick from the first message ("cancel my booking on 15/11 at 14:00",
            # "cancel the DEMO-C-00968 one"). The confirm step still protects the user.
            direct = match_booking_selection(message, cancellable)
            if direct is not None:
                state.selected_booking_id = direct.id
                state.original_lab_id = direct.lab_id
                state.original_start = direct.from_date_time
                state.original_end = direct.to_date_time
                state.selected_label = format_booking_choice(direct)
                state.phase = "confirming"
                return HandlerResult(
                    messages=[self._build_confirmation_prompt(state)],
                    choices=CANCEL_CONFIRM_CHOICES,
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            if not cancellable:
                return HandlerResult(
                    messages=[
                        "You don't have any bookings that can be cancelled right now."
                    ],
                    is_complete=True,
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            state.user_future_bookings = [
                b.model_dump(mode="json") for b in cancellable
            ]
            choices = [format_booking_choice(b) for b in cancellable]
            return HandlerResult(
                messages=[
                    "Here are your upcoming bookings. Which one would you like to cancel?"
                ],
                choices=choices,
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        # Second visit: match selection
        bookings = [
            UserBookingItem.model_validate(b) for b in state.user_future_bookings
        ]
        choices = [format_booking_choice(b) for b in bookings]
        selected = match_booking_selection(message, bookings)

        if selected is None:
            return HandlerResult(
                messages=[
                    "I couldn't tell which booking you mean. Please pick one from the "
                    "list (you can also type its number, e.g. '1'):"
                ],
                choices=choices,
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        # Store selection—original times arrive in server TZ naive from API
        state.selected_booking_id = selected.id
        state.original_lab_id = selected.lab_id
        state.original_start = selected.from_date_time
        state.original_end = selected.to_date_time
        state.selected_label = format_booking_choice(selected)
        state.user_future_bookings = None
        state.phase = "confirming"

        return HandlerResult(
            messages=[self._build_confirmation_prompt(state)],
            choices=CANCEL_CONFIRM_CHOICES,
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Phase: confirming — user approves/rejects cancellation
    # ------------------------------------------------------------------

    async def _confirm(
        self, message, state: BookingCancelState, history, ctx: HandlerContext
    ) -> HandlerResult:
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")
        # For cancel, "yes" = "Yes, Cancel" and "no" = "Keep it"
        has_yes, has_no = parse_confirmation(message, mode="cancel")

        # First entry or unrecognised input — re-show prompt
        if not has_yes and not has_no:
            return HandlerResult(
                messages=[self._build_confirmation_prompt(state)],
                choices=CANCEL_CONFIRM_CHOICES,
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        if has_yes:
            try:
                await ctx.emitter.emit(
                    "Cancelling your booking…", node="cancel_confirm"
                )
                await ctx.booking_service.cancel_booking(state.selected_booking_id)
                state.phase = "selecting"
                return HandlerResult(
                    messages=[
                        f"Booking cancelled: {state.selected_label or state.selected_booking_id}."
                    ],
                    is_complete=True,
                    follow_up=(
                        "Is there anything else you'd like to do? "
                        "I can help you book a new lab or view your other bookings."
                    ),
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            except httpx.HTTPStatusError as e:
                logger.error(
                    "HTTP error cancelling booking: %s", e.response.status_code
                )
                state.phase = "selecting"
                return HandlerResult(
                    messages=[
                        f"Server error ({e.response.status_code}). Could not cancel booking. Please try again."
                    ],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            except (httpx.RequestError, Exception) as e:
                logger.error("Network error cancelling booking: %s", e, exc_info=True)
                state.phase = "selecting"
                return HandlerResult(
                    messages=[
                        "Network error. Please check your connection and try again."
                    ],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

        # has_no — user kept the booking
        state.phase = "selecting"
        return HandlerResult(
            messages=["Ok, your booking is kept."],
            is_complete=True,
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_confirmation_prompt(state: BookingCancelState) -> str:
        time_info = ""
        if state.original_start and state.original_end:
            time_info = (
                f"\nDate: {state.original_start.strftime('%Y-%m-%d')}"
                f"\nTime: {state.original_start.strftime('%H:%M')} - {state.original_end.strftime('%H:%M')}"
            )
        what = state.selected_label or f"booking ID {state.selected_booking_id}"
        return (
            f"Are you sure you want to cancel this booking?\n{what}"
            f"{time_info}\n\nThis action cannot be undone."
        )
