"""BookingListHandler — conversational handler for viewing existing lab bookings.

No LLM is called — query type classification is keyword-matching only and
list formatting is template-based, satisfying the <3s NFR for list queries.

Phase transitions (state.phase):
  listing  ──(first turn)────────────► show list (is_complete=False for upcoming/next)
  listing  ──(history query)─────────► show history (is_complete=True)
  listing  ──(Cancel: button)────────► pre-fill booking.cancel (is_complete=True)
  listing  ──(Update: button)────────► pre-fill booking.update (is_complete=True)
  listing  ──(stale/unknown text)────► re-display from cache or re-fetch
  done     ──(any)───────────────────► terminal (is_complete=True)
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import httpx

from app.capabilities.base import HandlerContext, HandlerResult
from app.capabilities.booking.state import (
    BookingCancelState,
    BookingListState,
    BookingUpdateState,
)
from app.capabilities.booking.utils.format_booking import format_booking_choice
from app.core.intent import BOOKING_CANCEL, BOOKING_UPDATE
from app.schemas import UserBookingItem

logger = logging.getLogger(__name__)

_STATUS_LABELS: dict[str, str] = {
    "available": "Upcoming",
    "in-progress": "In Progress",
    "inprogress": "In Progress",
    "done": "Completed",
    "cancel": "Cancelled",
    "cancelled": "Cancelled",
    "pending": "Pending Approval",
}


def _label_status(raw: str) -> str:
    """Return human-readable status label, falling back to title-cased raw value."""
    return _STATUS_LABELS.get(raw.lower(), raw.replace("-", " ").title())


# Keyword → query type mapping (case-insensitive substring match, first match wins)
BOOKING_LIST_QUERY_KEYWORDS: dict[str, str] = {
    "next": "next",
    "coming up": "next",
    "immediate": "next",
    "soon": "next",
    "last time": "history",
    "before": "history",
    "past": "history",
    "recent": "history",
    "previous": "history",
    "history": "history",
}


class BookingListHandler:
    """Handles the booking list/status conversation flow."""

    capability = "booking.list"

    def initial_state(self) -> dict[str, Any]:
        """Return default BookingListState serialized for Redis."""
        return BookingListState().model_dump(mode="json")

    def welcome_messages(self) -> list[str] | None:
        return None

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Dispatch to the appropriate phase handler."""
        s = BookingListState.model_validate(state)

        match s.phase:
            case "listing":
                return await self._listing(message, s, ctx)
            case _:
                return self._empty_done(s)

    # ------------------------------------------------------------------
    # Phase: listing
    # ------------------------------------------------------------------

    async def _listing(
        self, message: str, state: BookingListState, ctx: HandlerContext
    ) -> HandlerResult:
        # Second+ visit: action button or fallback re-display
        if state.cached_bookings is not None:
            return await self._handle_action_button(message, state, ctx)

        # First visit: classify query, fetch, and display
        state.query_type = self._classify_query_type(message)

        if state.query_type == "history":
            return await self._fetch_and_show_history(state, ctx)

        return await self._fetch_and_show_upcoming(state, ctx)

    # ------------------------------------------------------------------
    # History queries (is_complete=True — terminal)
    # ------------------------------------------------------------------

    async def _fetch_and_show_history(
        self, state: BookingListState, ctx: HandlerContext
    ) -> HandlerResult:
        await ctx.emitter.emit("Fetching your booking history…", node="list_history")
        try:
            bookings = await ctx.booking_service.get_past_bookings()
        except httpx.HTTPError as exc:
            logger.error("Failed to fetch past bookings: %s", exc)
            state.phase = "done"
            return HandlerResult(
                messages=[
                    "Sorry, I couldn't retrieve your booking history right now. Please try again."
                ],
                is_complete=True,
                updated_state=state.model_dump(mode="json"),
                updated_history=[],
            )

        state.phase = "done"

        if not bookings:
            return HandlerResult(
                messages=["You don't have any past bookings yet."],
                is_complete=True,
                updated_state=state.model_dump(mode="json"),
                updated_history=[],
            )

        lines = ["Here are your recent bookings:"]
        for b in bookings:
            lines.append(
                f"• {format_booking_choice(b)} — Status: {_label_status(b.status)}"
            )

        return HandlerResult(
            messages=["\n".join(lines)],
            is_complete=True,
            follow_up="Need anything else? I can help you book, update, or cancel a lab.",
            updated_state=state.model_dump(mode="json"),
            updated_history=[],
        )

    # ------------------------------------------------------------------
    # Upcoming / next queries
    # ------------------------------------------------------------------

    async def _fetch_and_show_upcoming(
        self, state: BookingListState, ctx: HandlerContext
    ) -> HandlerResult:
        await ctx.emitter.emit("Fetching your bookings…", node="list_upcoming")
        try:
            bookings = await ctx.booking_service.get_user_bookings()
        except httpx.HTTPError as exc:
            logger.error("Failed to fetch user bookings: %s", exc)
            state.phase = "done"
            return HandlerResult(
                messages=[
                    "Sorry, I couldn't retrieve your bookings right now. Please try again."
                ],
                is_complete=True,
                updated_state=state.model_dump(mode="json"),
                updated_history=[],
            )

        # TASK-022: Filter to actionable statuses only (available, in-progress)
        bookings = [b for b in bookings if b.status in ("available", "in-progress")]

        if not bookings:
            state.phase = "done"
            return HandlerResult(
                messages=["You don't have any upcoming bookings."],
                choices=None,
                is_complete=True,
                updated_state=state.model_dump(mode="json"),
                updated_history=[],
            )

        # TASK-022: Do NOT cache bookings — list is read-only (is_complete=True on first show)
        if state.query_type == "next":
            return self._format_next_booking(bookings[0], state)

        return self._format_upcoming_list(bookings, state)

    def _format_upcoming_list(
        self, bookings: list[UserBookingItem], state: BookingListState
    ) -> HandlerResult:
        """Format all upcoming bookings as a read-only list (no action choices)."""
        lines = ["Here are your upcoming bookings:"]
        for b in bookings:
            entry = format_booking_choice(b)
            lines.append(f"• {entry}")

        return HandlerResult(
            messages=["\n".join(lines)],
            choices=None,
            is_complete=True,
            updated_state=state.model_dump(mode="json"),
            updated_history=[],
        )

    def _format_next_booking(
        self, booking: UserBookingItem, state: BookingListState
    ) -> HandlerResult:
        """Format the very next booking with verbose details (read-only, no action choices)."""
        entry = format_booking_choice(booking)
        day = booking.from_date_time.strftime("%A, %d %B %Y")
        start = booking.from_date_time.strftime("%H:%M")
        end = booking.to_date_time.strftime("%H:%M")
        msg = (
            f"Your next booking:\n"
            f"• {entry}\n"
            f"  Date: {day}\n"
            f"  Time: {start} – {end}\n"
            f"  Code: {booking.booking_code}"
        )
        return HandlerResult(
            messages=[msg],
            choices=None,
            is_complete=True,
            updated_state=state.model_dump(mode="json"),
            updated_history=[],
        )

    # ------------------------------------------------------------------
    # Action button handling (dead code after TASK-022 — no cached_bookings populated;
    # remove in next cleanup sprint)
    # ------------------------------------------------------------------

    async def _handle_action_button(
        self, message: str, state: BookingListState, ctx: HandlerContext
    ) -> HandlerResult:
        bookings = [UserBookingItem.model_validate(b) for b in state.cached_bookings]

        if message.startswith("Cancel: "):
            entry_text = message[len("Cancel: ") :]
            selected = next(
                (b for b in bookings if format_booking_choice(b) == entry_text), None
            )
            if selected:
                return self._prefill_cancel(selected, state)
            # EC-3: stale button text — re-fetch
            state.cached_bookings = None
            return await self._fetch_and_show_upcoming(state, ctx)

        if message.startswith("Update: "):
            entry_text = message[len("Update: ") :]
            selected = next(
                (b for b in bookings if format_booking_choice(b) == entry_text), None
            )
            if selected:
                return self._prefill_update(selected, state)
            # EC-3: stale button text — re-fetch
            state.cached_bookings = None
            return await self._fetch_and_show_upcoming(state, ctx)

        # EC-4 reconnect / EC-5 free-text: re-display from cache (no API call)
        return self._format_upcoming_list(bookings, state)

    # ------------------------------------------------------------------
    # Pre-fill helpers
    # ------------------------------------------------------------------

    def _prefill_cancel(
        self, booking: UserBookingItem, state: BookingListState
    ) -> HandlerResult:
        """Build a HandlerResult that immediately starts booking.cancel at confirming phase.

        next_message="" (empty string, not None) so that the orchestrator does NOT
        forward the original button label ("Cancel: RLAB_20 — …") to the cancel
        handler.  Forwarding the button label would trigger parse_confirmation's
        \\bcancel\\b regex, causing has_no=True and silently exiting the confirming
        phase before the user sees the confirmation prompt.
        """
        prefill = BookingCancelState(
            phase="confirming",
            selected_booking_id=booking.id,
            original_lab_id=booking.lab_id,
            original_start=booking.from_date_time,
            original_end=booking.to_date_time,
        )
        return HandlerResult(
            messages=["Taking you to the cancellation flow…"],
            is_complete=True,
            next_capability=BOOKING_CANCEL,
            next_state=prefill.model_dump(mode="json"),
            next_message="",
            updated_state=state.model_dump(mode="json"),
            updated_history=[],
        )

    def _prefill_update(
        self, booking: UserBookingItem, state: BookingListState
    ) -> HandlerResult:
        """Build a HandlerResult that starts booking.update at selecting phase with one booking pre-loaded."""
        prefill = BookingUpdateState(
            phase="selecting",
            user_future_bookings=[booking.model_dump(mode="json")],
        )
        return HandlerResult(
            messages=["Taking you to the update flow…"],
            is_complete=True,
            next_capability=BOOKING_UPDATE,
            next_state=prefill.model_dump(mode="json"),
            next_message=format_booking_choice(booking),
            updated_state=state.model_dump(mode="json"),
            updated_history=[],
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _empty_done(self, state: BookingListState) -> HandlerResult:
        return HandlerResult(
            messages=["Your booking list is complete."],
            is_complete=True,
            updated_state=state.model_dump(mode="json"),
            updated_history=[],
        )

    @staticmethod
    def _classify_query_type(message: str) -> Literal["upcoming", "next", "history"]:
        """Classify message into a query type by keyword matching (no LLM)."""
        msg_lower = message.lower()
        for keyword, qtype in BOOKING_LIST_QUERY_KEYWORDS.items():
            if keyword in msg_lower:
                return qtype  # type: ignore[return-value]
        return "upcoming"
