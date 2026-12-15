"""BookingUpdateHandler — conversational handler for updating an existing lab booking.

Ports the logic from:
  ListBookingsNode (selecting phase)
  UpdateExtractNode + UpdateCheckingNode (extracting phase)
  UpdateConfirmNode (confirming phase)

Phase transitions (state.phase):
  selecting   ──(booking matched)──────────────► extracting  (or straight to confirming
                                                  when the first message already says
                                                  what to change)
  extracting  ──(fields extracted + valid + available)─► confirming (diff summary)
  extracting  ──(unavailable / invalid)────────► extracting (asks again)
  confirming  ──(yes)─────────────────────────► [complete]
  confirming  ──(no)──────────────────────────► extracting  (clears draft)
  confirming  ──(anything else)───────────────► extracting  (treated as a correction)

Notes on behaviour changes (vs. the first version):
  * The user no longer has to type "done". As soon as at least one change is
    extracted (and no clarification is needed) the diff is shown for Yes/No.
    "No" / a correction lets them keep editing.
  * Changing only the start time keeps the original duration (end shifts too).
  * Times are validated (past, end<=start, min/max duration) before the
    availability check, so the backend never sees an impossible update.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessagesTypeAdapter

from app.utils.llm_metrics import run_measured
from app.capabilities.base import HandlerContext, HandlerResult
from app.utils.history import trim_history
from app.capabilities.booking.agents.update_extract_agent import (
    UpdateExtractAgentDeps,
    create_update_extract_agent,
)
from app.capabilities.booking.confirm_utils import CONFIRM_CHOICES, parse_confirmation
from app.capabilities.booking.state import BookingUpdateState
from app.capabilities.booking.utils.format_booking import format_booking_choice
from app.capabilities.booking.utils.select_booking import match_booking_selection
from app.schemas import BookingUpdateRequest, UserBookingItem
from app.utils.timezone import (
    client_naive_to_server_naive,
    client_now_naive,
    server_naive_to_client_naive,
)

logger = logging.getLogger(__name__)
_DT_FMT = "%Y-%m-%d %H:%M"
_BOOKING_CODE_RE = re.compile(r"\bBOOKING-[A-Za-z0-9]+\b", re.IGNORECASE)
_UPDATABLE_STATUSES = {"available", "in-progress"}
_REFERENTIAL_PHRASES = frozenset(
    {"above", "that", "this", "it", "previous", "last", "the one", "same"}
)
_ALLOWED_DRAFT_KEYS = (
    "lab_id",
    "lab_project",
    "booking_reason",
    "from_date_time",
    "to_date_time",
)
_WHAT_TO_CHANGE = (
    "What would you like to change? You can update the lab, project, time, or reason "
    "(e.g. 'move it to tomorrow 14:00-16:00' or 'change the reason to calibration')."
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


def _to_dt(v: Any) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    try:
        return datetime.fromisoformat(str(v)).replace(tzinfo=None)
    except ValueError:
        return None


class BookingUpdateHandler:
    """Handles the update-an-existing-booking conversation flow."""

    capability = "booking.update"

    def __init__(self, model) -> None:
        self._update_extract_agent = create_update_extract_agent(model)

    # ------------------------------------------------------------------
    # CapabilityHandler protocol
    # ------------------------------------------------------------------

    def initial_state(self) -> dict[str, Any]:
        return BookingUpdateState().model_dump(mode="json")

    def welcome_messages(self) -> list[str] | None:
        return None

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        s = BookingUpdateState.model_validate(state)
        h = ModelMessagesTypeAdapter.validate_python(history)

        match s.phase:
            case "selecting":
                return await self._select(message, s, h, ctx)
            case "extracting":
                return await self._extract(message, s, h, ctx)
            case "confirming":
                return await self._confirm(message, s, h, ctx)
            case _:
                logger.error("Unknown phase '%s' in BookingUpdateState", s.phase)
                s.phase = "selecting"
                return await self._select(message, s, h, ctx)

    # ------------------------------------------------------------------
    # Phase: selecting — fetch & match a booking
    # ------------------------------------------------------------------

    def _apply_selection(
        self, state: BookingUpdateState, booking: UserBookingItem
    ) -> None:
        state.selected_booking_id = booking.id
        state.original_lab_id = booking.lab_id
        state.original_start = booking.from_date_time
        state.original_end = booking.to_date_time
        state.selected_label = format_booking_choice(booking)
        state.user_future_bookings = None
        state.update_draft = {}
        state.phase = "extracting"

    async def _selected(
        self,
        message: str,
        state: BookingUpdateState,
        history,
        ctx: HandlerContext,
        try_extract: bool,
    ) -> HandlerResult:
        """Response right after a booking was picked.

        When the same message probably already contains the change
        ("move my 15/11 booking to 16/11 9:00-11:00"), run the extractor
        immediately instead of asking "what would you like to change?".
        """
        if try_extract:
            result = await self._extract(message, state, history, ctx, quiet=True)
            if result is not None:
                return result
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")
        return HandlerResult(
            messages=[f"Booking selected: {state.selected_label}\n\n{_WHAT_TO_CHANGE}"],
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    async def _select(
        self, message, state: BookingUpdateState, history, ctx: HandlerContext
    ) -> HandlerResult:
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")

        # First visit: fetch bookings
        if state.user_future_bookings is None:
            await ctx.emitter.emit("Fetching your bookings…", node="update_list")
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
                    if matched.status in _UPDATABLE_STATUSES:
                        self._apply_selection(state, matched)
                        return await self._selected(
                            message, state, history, ctx, try_extract=True
                        )
                    return HandlerResult(
                        messages=[
                            f"Booking {code} cannot be updated — its status is '{matched.status}'."
                        ],
                        is_complete=True,
                        updated_state=state.model_dump(mode="json"),
                        updated_history=serialized_h,
                    )
                # Code present but not found — show filtered list with error prefix
                updatable = [b for b in all_bookings if b.status in _UPDATABLE_STATUSES]
                if not updatable:
                    return HandlerResult(
                        messages=[
                            f"I couldn't find booking {code} in your bookings, "
                            "and you have no bookings that can be updated right now."
                        ],
                        is_complete=True,
                        updated_state=state.model_dump(mode="json"),
                        updated_history=serialized_h,
                    )
                state.user_future_bookings = [
                    b.model_dump(mode="json") for b in updatable
                ]
                choices = [format_booking_choice(b) for b in updatable]
                return HandlerResult(
                    messages=[
                        f"I couldn't find booking {code} in your bookings. "
                        "Here are the ones you can update:"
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
                    if matched.status in _UPDATABLE_STATUSES:
                        self._apply_selection(state, matched)
                        return await self._selected(
                            message, state, history, ctx, try_extract=True
                        )
                    return HandlerResult(
                        messages=[
                            f"Booking {matched.booking_code} cannot be updated "
                            f"— its status is '{matched.status}'."
                        ],
                        is_complete=True,
                        updated_state=state.model_dump(mode="json"),
                        updated_history=serialized_h,
                    )
                # last_booking_id no longer in fetched list — fall through to show list

            # TASK-021: Status filter — only updatable bookings
            updatable = [b for b in all_bookings if b.status in _UPDATABLE_STATUSES]
            if not updatable:
                return HandlerResult(
                    messages=[
                        "You don't have any bookings that can be updated right now."
                    ],
                    is_complete=True,
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            # Direct pick from the first message ("update my 15/11 booking …")
            direct = match_booking_selection(message, updatable)
            if direct is not None:
                self._apply_selection(state, direct)
                return await self._selected(message, state, history, ctx, try_extract=True)

            state.user_future_bookings = [b.model_dump(mode="json") for b in updatable]
            choices = [format_booking_choice(b) for b in updatable]
            return HandlerResult(
                messages=[
                    "Here are your upcoming bookings. Which one would you like to update?"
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

        self._apply_selection(state, selected)
        # The selection message is a button label — nothing to extract from it.
        return await self._selected(message, state, history, ctx, try_extract=False)

    # ------------------------------------------------------------------
    # Phase: extracting — accumulate partial update fields
    # ------------------------------------------------------------------

    async def _extract(
        self,
        message,
        state: BookingUpdateState,
        history,
        ctx: HandlerContext,
        quiet: bool = False,
    ) -> HandlerResult | None:
        """Extract the requested changes.

        quiet=True (used right after selection): return None when nothing
        was extracted so the caller can show its own "what to change?" prompt.
        """
        await ctx.emitter.emit("Processing your update…", node="update_extract")

        deps = UpdateExtractAgentDeps(
            lab_service=ctx.lab_service,
            emitter=ctx.emitter,
            utc_offset_minutes=ctx.utc_offset_minutes,
            current_state=state,
            last_bot_message=getattr(ctx, "last_bot_message", None),
        )
        result = await run_measured(
            self._update_extract_agent, "booking.update_extract", message, deps=deps, message_history=trim_history(history)
        )
        output = result.output
        updated_h = trim_history(history + result.new_messages())
        serialized_h = ModelMessagesTypeAdapter.dump_python(updated_h, mode="json")

        new_fields = output.updated_fields.model_dump(mode="json", exclude_none=True)
        new_fields = {k: v for k, v in new_fields.items() if k in _ALLOWED_DRAFT_KEYS}
        logger.info(
            "update diag | message=%r | new_fields=%s | is_done=%s | question=%r",
            message,
            new_fields,
            output.is_done,
            output.clarification_question,
        )

        if quiet and not new_fields and not output.is_done:
            return None

        if new_fields:
            state.update_draft = {**state.update_draft, **new_fields}

        # The model needs more information
        if output.clarification_question and not new_fields:
            return HandlerResult(
                messages=[output.clarification_question],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        # Nothing understood this turn
        if not new_fields and not state.update_draft:
            return HandlerResult(
                messages=[
                    "I didn't catch what you want to change. " + _WHAT_TO_CHANGE
                ],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        if not new_fields and not output.is_done:
            # e.g. "hmm" while a draft exists — show what we have so far
            return await self._to_confirm(state, serialized_h, ctx)

        # Fields extracted (or user said done) → validate → availability → confirm
        error = self._normalize_and_validate_times(state, ctx)
        if error:
            return HandlerResult(
                messages=[error],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        time_or_lab_changed = any(
            k in state.update_draft
            for k in ("from_date_time", "to_date_time", "lab_id")
        )
        if time_or_lab_changed:
            return await self._check_availability(state, serialized_h, ctx)

        return await self._to_confirm(state, serialized_h, ctx)

    async def _to_confirm(
        self, state: BookingUpdateState, serialized_h, ctx: HandlerContext
    ) -> HandlerResult:
        state.phase = "confirming"
        return HandlerResult(
            messages=[await self._build_diff_summary(state, ctx)],
            choices=CONFIRM_CHOICES,
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Time normalisation / validation
    # ------------------------------------------------------------------

    def _normalize_and_validate_times(
        self, state: BookingUpdateState, ctx: HandlerContext
    ) -> str | None:
        """Complete partial time changes and validate them.

        Works in CLIENT local time (the draft is client-naive, originals are
        server-naive). Returns an error message, or None when valid.
        """
        draft = state.update_draft
        new_start = _to_dt(draft.get("from_date_time"))
        new_end = _to_dt(draft.get("to_date_time"))
        if new_start is None and new_end is None:
            return None

        orig_start = (
            server_naive_to_client_naive(state.original_start, ctx.utc_offset_minutes)
            if state.original_start
            else None
        )
        orig_end = (
            server_naive_to_client_naive(state.original_end, ctx.utc_offset_minutes)
            if state.original_end
            else None
        )

        # Only start changed → keep the original duration
        if new_start and new_end is None and orig_start and orig_end:
            new_end = new_start + (orig_end - orig_start)
            draft["to_date_time"] = new_end.isoformat()
        # Only end changed → keep the original start
        if new_end and new_start is None:
            new_start = orig_start

        if new_start is None or new_end is None:
            return None

        if new_end <= new_start:
            draft.pop("from_date_time", None)
            draft.pop("to_date_time", None)
            return "The end time must be after the start time. Please give me the new start and end times."

        duration = new_end - new_start
        max_mins = ctx.settings.MAX_BOOKING_DURATION_MINUTES
        min_mins = ctx.settings.MIN_BOOKING_DURATION_MINUTES
        if duration > timedelta(minutes=max_mins):
            draft.pop("from_date_time", None)
            draft.pop("to_date_time", None)
            return f"Bookings cannot exceed {max_mins // 60} hours. Please give me a shorter time range."
        if duration < timedelta(minutes=min_mins):
            draft.pop("to_date_time", None)
            return f"Bookings must be at least {min_mins} minutes. Please adjust the end time."

        if "from_date_time" in draft:
            now = client_now_naive(ctx.utc_offset_minutes)
            if new_start < now - timedelta(minutes=1):
                draft.pop("from_date_time", None)
                draft.pop("to_date_time", None)
                return "That time has already passed. When would you like to move the booking to?"

        state.update_draft = draft
        return None

    # ------------------------------------------------------------------
    # Availability check for updated time/lab
    # ------------------------------------------------------------------

    async def _check_availability(
        self, state: BookingUpdateState, serialized_h, ctx: HandlerContext
    ) -> HandlerResult:
        await ctx.emitter.emit("Checking availability…", node="update_checking")
        draft = state.update_draft

        lab_id = draft.get("lab_id") or state.original_lab_id

        raw_start = _to_dt(draft.get("from_date_time"))
        raw_end = _to_dt(draft.get("to_date_time"))

        new_start_server = (
            client_naive_to_server_naive(raw_start, ctx.utc_offset_minutes)
            if raw_start
            else state.original_start
        )
        new_end_server = (
            client_naive_to_server_naive(raw_end, ctx.utc_offset_minutes)
            if raw_end
            else state.original_end
        )

        try:
            is_available = await ctx.booking_service.check_availability_excluding_slot(
                lab_id=lab_id,
                start=new_start_server,
                end=new_end_server,
                # Only exclude our own slot when the lab is unchanged
                excl_start=state.original_start if lab_id == state.original_lab_id else None,
                excl_end=state.original_end if lab_id == state.original_lab_id else None,
            )
        except Exception as e:
            logger.error("Availability check failed: %s", e, exc_info=True)
            return HandlerResult(
                messages=[
                    "Sorry, I couldn't check availability right now. Please try again."
                ],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        if is_available:
            return await self._to_confirm(state, serialized_h, ctx)

        # Not available — remove time fields so user re-specifies
        draft.pop("from_date_time", None)
        draft.pop("to_date_time", None)
        state.update_draft = draft
        return HandlerResult(
            messages=[
                "That time slot is already taken for this lab. "
                "Please give me a different time."
            ],
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Phase: confirming — user approves/rejects the diff
    # ------------------------------------------------------------------

    async def _confirm(
        self, message, state: BookingUpdateState, history, ctx: HandlerContext
    ) -> HandlerResult:
        has_yes, has_no = parse_confirmation(message)
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")

        # Not a yes/no (or "no, make it 3pm instead") → treat as a correction
        is_bare_no = has_no and len(message.split()) <= 2
        if (not has_yes and not has_no) or (has_no and not is_bare_no):
            state.phase = "extracting"
            return await self._extract(message, state, history, ctx)

        if has_yes:
            draft = state.update_draft
            update_data: dict = {}
            for k, v in draft.items():
                if k not in _ALLOWED_DRAFT_KEYS:
                    continue
                if k in ("from_date_time", "to_date_time"):
                    v = client_naive_to_server_naive(_to_dt(v), ctx.utc_offset_minutes)
                update_data[k] = v

            try:
                await ctx.emitter.emit("Updating your booking…", node="update_confirm")
                request = BookingUpdateRequest(**update_data)
                result = await ctx.booking_service.update_booking(
                    state.selected_booking_id, request
                )
                state.phase = "extracting"
                state.update_draft = {}
                return HandlerResult(
                    messages=[
                        f"Booking updated!\n"
                        f"Booking ID: {result.id}\n"
                        f"Your booking has been successfully updated."
                    ],
                    is_complete=True,
                    last_booking_id=result.id,
                    follow_up=(
                        "Is there anything else you'd like to change? "
                        "I can help with other bookings or answer policy questions."
                    ),
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            except httpx.HTTPStatusError as e:
                logger.error(
                    "HTTP error updating booking: %s - %s",
                    e.response.status_code,
                    e.response.text,
                )
                msg = self._update_http_error(e.response.status_code)
                state.phase = "extracting"
                state.update_draft = {}
                return HandlerResult(
                    messages=[msg],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            except (httpx.RequestError, Exception) as e:
                logger.error("Network error updating booking: %s", e, exc_info=True)
                state.phase = "extracting"
                state.update_draft = {}
                return HandlerResult(
                    messages=[
                        "Network error. Please check your connection and try again."
                    ],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

        # bare "no" — user rejected
        state.phase = "extracting"
        state.update_draft = {}
        return HandlerResult(
            messages=["No problem, nothing was changed. What would you like to change instead?"],
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    async def _build_diff_summary(state: BookingUpdateState, ctx: HandlerContext) -> str:
        draft = state.update_draft or {}
        lab_names: dict[int, str] = {}
        project_names: dict[int, str] = {}
        try:
            if "lab_id" in draft:
                labs = await ctx.lab_service.get_lab_informations()
                lab_names = {
                    lab.id: (
                        f"{lab.lab_name} - {lab.computer.computer_name}"
                        if lab.computer
                        else lab.lab_name
                    )
                    for lab in labs
                }
            if "lab_project" in draft:
                projects = await ctx.lab_service.get_lab_projects()
                project_names = {p.id: p.project_name for p in projects}
        except Exception as e:  # names are cosmetic — never fail the turn
            logger.warning("Could not resolve lab/project names for diff: %s", e)

        lines = []
        if state.selected_label:
            lines.append(f"Booking: {state.selected_label}\n")
        lines.append("Here are the changes you want to make:\n")
        if "lab_id" in draft:
            lines.append(f"• Lab: {lab_names.get(draft['lab_id'], draft['lab_id'])}")
        if "lab_project" in draft:
            lines.append(
                f"• Project: {project_names.get(draft['lab_project'], draft['lab_project'])}"
            )
        if "booking_reason" in draft:
            lines.append(f"• Reason: {draft['booking_reason']}")
        start = _to_dt(draft.get("from_date_time"))
        end = _to_dt(draft.get("to_date_time"))
        if start:
            lines.append(f"• Start: {start.strftime(_DT_FMT)}")
        if end:
            lines.append(f"• End: {end.strftime(_DT_FMT)}")
        lines.append("\nConfirm these changes? (You can also tell me something else to change.)")
        return "\n".join(lines)

    @staticmethod
    def _update_http_error(status_code: int) -> str:
        if status_code == 409:
            return (
                "That time slot is no longer available. Please choose different times."
            )
        if status_code == 400:
            return "The server rejected the update. Please review your changes."
        return f"Server error ({status_code}). Please try again."