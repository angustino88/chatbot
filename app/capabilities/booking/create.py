"""BookingCreateHandler — conversational handler for creating a new lab booking.

Ports the logic from:
  ExtractNode → _extract()
  CheckingNode → _check_availability()
  ConfirmNode → _confirm()
  RecommendNode → _recommend()

Phase transitions (state.phase):
  extracting  ──(all slots filled + available)──► confirming
  extracting  ──(all slots filled + unavailable)─► recommending
  confirming  ──(yes)──────────────────────────► [complete]
  confirming  ──(no)───────────────────────────► extracting
  recommending──(slot chosen)──────────────────► re-check → confirming/recommending
  recommending──(change manually)──────────────► extracting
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
from app.capabilities.booking.agents.extract_agent import (
    ExtractAgentDeps,
    create_extract_agent,
)
from app.capabilities.booking.agents.recommend_agent import (
    RecommendAgentDeps,
    create_recommend_agent,
)
from app.capabilities.booking.confirm_utils import CONFIRM_CHOICES, parse_confirmation
from app.capabilities.booking.state import BookingCreateState
from app.capabilities.booking.utils.format_slot import format_slot
from app.schemas import AvailabilityCheckRequest, BookingRequest, NearestSlotQuery
from app.utils.timezone import (
    client_naive_to_server_naive,
    client_now_naive,
    server_naive_to_client_naive,
)

logger = logging.getLogger(__name__)


def _lab_choice_label(lab) -> str:
    """Return the frontend label used to select a lab."""
    computer_name = lab.computer.computer_name if lab.computer else "No computer"
    return f"{lab.lab_name} - {computer_name}"


def _format_recommendation_choice(
    slot: dict[str, str], lab_name: str | None, now: datetime
) -> str:
    """Format a single slot recommendation choice label.

    Produces ``"LAB_NAME — Today 14:00 to 16:00"`` when lab_name is given,
    or plain ``"Today 14:00 to 16:00"`` when lab_name is None.
    """
    start = datetime.fromisoformat(slot["from"])
    end = datetime.fromisoformat(slot["to"])
    time_label = format_slot(start, end, now)
    return f"{lab_name} — {time_label}" if lab_name else time_label


_SLOT_QUESTIONS: dict[str, str] = {
    "start": """Hi! I can help you book a lab.\nPlease provide the lab name, project name, date, time, and purpose.\nExample: 'Book lab DEMO-C-00968 for project Alpha tomorrow from 2:00 PM to 4:00 PM for debugging.'
        """,
    "project": "Which project should I book the lab under?",
    "lab": "Which lab would you like to book?",
    "start time": "What time would you like to start?",
    "end time": "What time would you like to finish?",
    "reason": "What is the purpose of this booking?",
}


def _targeted_question(state: BookingCreateState) -> str:
    """Return a targeted follow-up question for the first missing field.

    Falls back to a generic prompt only when missing_fields is unexpectedly empty.
    """
    missing = state.missing_fields
    has_extracted_value = any(
        value is not None
        for value in (
            state.project_id,
            state.project_name,
            state.lab_id,
            state.lab_name,
            state.start_time,
            state.end_time,
            state.booking_reason,
        )
    )
    if len(missing) == 5 and not has_extracted_value:
        return _SLOT_QUESTIONS.get("start", "Could you clarify what you'd like to book?")
    if missing:
        return _SLOT_QUESTIONS.get(missing[0], f"Could you provide the {missing[0]}?")
    return "Could you clarify what you'd like to book?"


_ORDINAL_WORDS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "đầu tiên": 1, "thứ nhất": 1, "thứ hai": 2,
    "thứ ba": 3, "thứ tư": 4,
}


def _pick_index(message: str, count: int) -> int | None:
    """Return a 0-based index for replies like "2", "#2", "option 2", "the second one"."""
    low = re.sub(r"\s+", " ", message.strip().lower())
    m = re.fullmatch(
        r"(?:the |option |number |no\.? ?|#|số |cái |chọn )?(\d{1,2})(?: one)?\.?", low
    )
    if m:
        idx = int(m.group(1))
        return idx - 1 if 1 <= idx <= count else None
    for word, idx in _ORDINAL_WORDS.items():
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", low) and len(low) <= 25:
            return idx - 1 if idx <= count else None
    return None


def _summary_text(state: BookingCreateState, header: str = "Booking is available!") -> str:
    return (
        f"{header}\n\n"
        f"Lab: {state.lab_name}\n"
        f"Project: {state.project_name}\n"
        f"Date: {state.start_time.strftime('%Y-%m-%d (%A)')}\n"
        f"Time: {state.start_time.strftime('%H:%M')} - {state.end_time.strftime('%H:%M')}\n"
        f"Reason: {state.booking_reason}\n\n"
        f"Please confirm your booking (or tell me what to change)."
    )


class BookingCreateHandler:
    """Handles the create-a-new-booking conversation flow."""

    capability = "booking.create"

    def __init__(self, model) -> None:
        self._extract_agent = create_extract_agent(model)
        self._recommend_agent = create_recommend_agent(model)

    # ------------------------------------------------------------------
    # CapabilityHandler protocol
    # ------------------------------------------------------------------

    def initial_state(self) -> dict[str, Any]:
        return BookingCreateState().model_dump(mode="json")

    def welcome_messages(self) -> list[str] | None:
        return [
            "Hi! I can help you book a lab.",
            "Please provide the lab name, project name, date, time, and purpose.",
            "Example: 'Book lab DEMO-C-00968 for project Alpha tomorrow from 2:00 PM to 4:00 PM for debugging.'",
        ]

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        s = BookingCreateState.model_validate(state)
        h = ModelMessagesTypeAdapter.validate_python(history)

        match s.phase:
            case "extracting":
                return await self._extract(message, s, h, ctx)
            case "confirming":
                return await self._confirm(message, s, h, ctx)
            case "recommending":
                return await self._recommend(message, s, h, ctx)
            case _:
                logger.error("Unknown phase '%s' in BookingCreateState", s.phase)
                s.phase = "extracting"
                return await self._extract(message, s, h, ctx)

    # ------------------------------------------------------------------
    # Phase: extracting — LLM slot filling
    # ------------------------------------------------------------------

    async def _extract(
        self, message, state: BookingCreateState, history, ctx: HandlerContext
    ) -> HandlerResult:
        await ctx.emitter.emit("Extracting booking details…", node="extract")

        # ── Resolve a reply to our own lab question deterministically ────
        # ("Did you mean lab X?" → "yes"; "Which one?" → "2" / "the second one").
        # The extract LLM never sees those handler-generated questions, so
        # without this it treated "yes" / "2" as meaningless (or as a lab query).
        lab_locked = False
        prior_lab_id = state.lab_id
        pending = state.pending_lab_ids or []
        state.pending_lab_ids = None
        if pending:
            try:
                all_labs = await ctx.lab_service.get_lab_informations(emitter=ctx.emitter)
            except Exception:
                all_labs = []
            by_id = {lab.id: lab for lab in all_labs}
            offered = [by_id[i] for i in pending if i in by_id]
            chosen = None
            low = message.strip().lower()
            for lab in offered:
                if low in (lab.lab_name.lower(), _lab_choice_label(lab).lower()):
                    chosen = lab
                    break
            if chosen is None:
                idx = _pick_index(message, len(offered))
                if idx is not None:
                    chosen = offered[idx]
            if chosen is None and len(offered) == 1:
                has_yes, has_no = parse_confirmation(message)
                if has_yes:
                    chosen = offered[0]
                elif has_no and len(message.split()) <= 2:
                    return HandlerResult(
                        messages=["OK. Which lab would you like to book? (lab or computer name)"],
                        updated_state=state.model_dump(mode="json"),
                        updated_history=ModelMessagesTypeAdapter.dump_python(
                            history, mode="json"
                        ),
                    )
            if chosen is not None:
                state.lab_id = chosen.id
                state.lab_name = chosen.lab_name
                lab_locked = True

        deps = ExtractAgentDeps(
            lab_service=ctx.lab_service,
            emitter=ctx.emitter,
            utc_offset_minutes=ctx.utc_offset_minutes,
            current_state=state,
            last_bot_message=getattr(ctx, "last_bot_message", None),
        )
        result = await run_measured(
            self._extract_agent, "booking.extract", message, deps=deps, message_history=trim_history(history)
        )
        new_state = result.output.current_booking
        question = result.output.clarification_question
        # Control fields are owned by the handler, never by the LLM output.
        new_state.phase = "extracting"
        new_state.recommended_slots = None
        new_state.pending_lab_ids = None
        missing_before_guards = list(new_state.missing_fields)
        await self._apply_slot_guards(message, state, new_state, deps, ctx)
        if question and new_state.missing_fields != missing_before_guards:
            # The guard filled what the LLM was asking about ("Which project?")
            # → ask about the first field that is really still missing.
            question = None
        updated_h = trim_history(history + result.new_messages())
        serialized_h = ModelMessagesTypeAdapter.dump_python(updated_h, mode="json")

        # ── Diagnostics: exactly what the extract agent produced ─────────
        logger.info(
            "extract diag | message=%r | lab_query=%r explicit=%s | "
            "lab_candidates=%s | current_booking=%s | clarification_question=%r | "
            "missing=%s",
            message,
            deps.lab_query,
            deps.lab_query_explicit,
            deps.lab_candidates,
            new_state.model_dump(mode="json"),
            question,
            new_state.missing_fields,
        )

        # ── Lab resolution fallback (LLM left lab unresolved) ────────────
        # Accept only an exact lab-name selection deterministically. An LLM
        # choice is not reliable when multiple substring/fuzzy candidates exist.
        #
        # Guard: this fuzzy block runs on EVERY extract turn. Previously, when the
        # user was answering a different slot ("debugging", "2pm to 4pm",
        # "project Alpha"), the leftover words were fuzzy-matched against
        # lab/computer/sample names and could wipe an already chosen lab and ask
        # "I found labs matching 'debugging'". Only run it when the lab is still
        # unknown, or when the user explicitly named a lab ("lab X"/"computer X").
        if lab_locked:
            new_state.lab_id = state.lab_id
            new_state.lab_name = state.lab_name
        run_lab_fuzzy = not lab_locked and (
            prior_lab_id is None or deps.lab_query_explicit
        )
        if not run_lab_fuzzy:
            deps.lab_candidates = []
            deps.lab_query = None
        needles = {message.strip().lower(), (deps.lab_query or "").lower()} - {""}
        exact = next(
            (
                lab
                for lab in deps.labs
                if lab.lab_name.lower() in needles
                or _lab_choice_label(lab).lower() in needles
            ),
            None,
        )
        exact_score_candidates = [
            candidate
            for candidate in deps.lab_candidates
            if candidate["score"] == 100.0
        ]
        if exact is None and len(exact_score_candidates) == 1:
            exact_candidate = exact_score_candidates[0]
            exact = next(
                (lab for lab in deps.labs if lab.id == exact_candidate["id"]), None
            )
        if exact is not None:
            new_state.lab_id = exact.id
            new_state.lab_name = exact.lab_name
            if question and exact.lab_name.lower() in question.lower():
                question = None
        elif len(deps.lab_candidates) > 1 and (
            deps.lab_query_explicit or deps.lab_candidates[0]["score"] >= 85
        ):
            # Clear any lab guessed by the model and require the user to choose.
            new_state.lab_id = None
            new_state.lab_name = None
            labs_by_id = {lab.id: lab for lab in deps.labs}
            if len(deps.lab_candidates) > 4:
                deps.lab_candidates = deps.lab_candidates[:4]
                prompt = f"I found several labs matching '{deps.lab_query}'. There are several options. Which one do you mean? Here are the top 4:"
            else:
                prompt = f"I found labs matching '{deps.lab_query}'. Which one do you mean?"
            choices = [
                _lab_choice_label(labs_by_id[c["id"]])
                for c in deps.lab_candidates
                if c["id"] in labs_by_id
            ]
            logger.info("extract diag | returning ambiguous lab choices=%s", choices)
            new_state.pending_lab_ids = [
                c["id"] for c in deps.lab_candidates if c["id"] in labs_by_id
            ]
            return HandlerResult(
                messages=[prompt],
                choices=choices,
                updated_state=new_state.model_dump(mode="json"),
                updated_history=serialized_h,
            )
        elif new_state.lab_id is None and deps.lab_candidates and (
            deps.lab_query_explicit or deps.lab_candidates[0]["score"] >= 85
        ):
            candidate = deps.lab_candidates[0]
            matched_lab = next(
                (lab for lab in deps.labs if lab.id == candidate["id"]), None
            )
            choices = [
                _lab_choice_label(matched_lab) if matched_lab else candidate["name"]
            ]
            logger.info("extract diag | returning single lab choice=%s", choices)
            if matched_lab:
                new_state.pending_lab_ids = [matched_lab.id]
            return HandlerResult(
                messages=[f"Did you mean lab {choices[0]}?"],
                choices=choices,
                updated_state=new_state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        # ── Time validation ─────────────────────────────────────────────
        if new_state.start_time and new_state.end_time:
            if new_state.start_time >= new_state.end_time:
                return HandlerResult(
                    messages=[
                        "End time must be after start time. Please provide valid times."
                    ],
                    updated_state=new_state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            duration = new_state.end_time - new_state.start_time
            max_mins = ctx.settings.MAX_BOOKING_DURATION_MINUTES
            min_mins = ctx.settings.MIN_BOOKING_DURATION_MINUTES

            if duration > timedelta(minutes=max_mins):
                new_state.start_time = None
                new_state.end_time = None
                return HandlerResult(
                    messages=[
                        f"Bookings cannot exceed {max_mins // 60} hours. Please provide new start and end times."
                    ],
                    updated_state=new_state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

            if duration < timedelta(minutes=min_mins):
                new_state.end_time = None
                return HandlerResult(
                    messages=[
                        f"Bookings must be at least {min_mins} minutes. Please adjust your end time."
                    ],
                    updated_state=new_state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

        if new_state.start_time:
            now = client_now_naive(ctx.utc_offset_minutes)
            _GRACE = timedelta(minutes=1)
            if new_state.start_time < now - _GRACE:
                # Clearly in the past (more than 1 minute ago) — ask for correction
                new_state.start_time = None
                new_state.end_time = None
                return HandlerResult(
                    messages=[
                        "The time you specified has already passed. When would you like to book instead?"
                    ],
                    updated_state=new_state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            # Forward-snap: if start is within 1 minute of now (including exact "now"),
            # bump it 1 minute ahead to avoid backend rejection due to LLM processing latency.
            if new_state.start_time < now + _GRACE:
                duration = (
                    new_state.end_time - new_state.start_time
                    if new_state.end_time
                    else None
                )
                new_state.start_time = now + _GRACE
                if duration is not None:
                    new_state.end_time = new_state.start_time + duration

        # ── All slots filled? ───────────────────────────────────────────
        # All slots filled → check right away. The LLM sometimes still returns a
        # "shall I book it?" question; the confirm step already covers that.
        if not new_state.missing_fields:
            return await self._check_availability(new_state, serialized_h, ctx)

        response = question or _targeted_question(new_state)
        logger.info(
            "extract diag | response=%r | persisted_state=%s",
            response,
            new_state.model_dump(mode="json"),
        )
        return HandlerResult(
            messages=[response],
            updated_state=new_state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Deterministic guards on top of the LLM output (test sheet A03/A06/A18)
    # ------------------------------------------------------------------

    async def _apply_slot_guards(
        self,
        message: str,
        prev: BookingCreateState,
        new: BookingCreateState,
        deps: ExtractAgentDeps,
        ctx: HandlerContext,
    ) -> None:
        """Fix the LLM's most common slot mistakes, in place on ``new``.

        A03 — the user answers the purpose question with a word that looks like
              a sample/computer name → the LLM switched the lab and asked for
              the purpose again. Now: an already chosen lab only changes when
              the user names the new lab/computer explicitly, and a short reply
              to the purpose question is taken as the reason.
        A06 — "project Alpha" not resolved → bot asked "Which project?".
              Now: exact project-name match in the message (or the name the
              LLM returned without an ID) fills project_id deterministically.
        A18 — "how about 6pm?" while start/end are known → the LLM could not
              tell start from end. Now: a new start with an unchanged/missing
              end keeps the previous duration.
        """
        low = message.lower()
        asked = prev.missing_fields[0] if prev.missing_fields else None

        # ── Lab: never switch an already chosen lab implicitly ───────────
        if prev.lab_id is not None and new.lab_id != prev.lab_id:
            new_lab = next((lab for lab in deps.labs if lab.id == new.lab_id), None)
            named = new_lab is not None and any(
                n and n.lower() in low
                for n in (
                    new_lab.lab_name,
                    new_lab.computer.computer_name if new_lab.computer else None,
                )
            )
            if not (deps.lab_query_explicit or named):
                logger.info(
                    "slot guard | reverting implicit lab change %s -> %s",
                    prev.lab_id,
                    new.lab_id,
                )
                new.lab_id, new.lab_name = prev.lab_id, prev.lab_name

        # ── Reason: a short answer to "What is the purpose?" IS the reason ─
        if asked == "reason" and not new.booking_reason:
            has_yes, has_no = parse_confirmation(message)
            words = message.split()
            if words and len(words) <= 8 and not (has_yes or has_no):
                new.booking_reason = message.strip()

        # ── Project: resolve by exact name when the LLM left the ID empty ─
        if new.project_id is None or not new.project_name:
            try:
                projects = await ctx.lab_service.get_lab_projects(emitter=ctx.emitter)
            except Exception:
                projects = []
            by_name = {p.project_name.lower(): p for p in projects}
            match = None
            if new.project_id is not None:
                match = next((p for p in projects if p.id == new.project_id), None)
            elif new.project_name and new.project_name.lower() in by_name:
                match = by_name[new.project_name.lower()]
            else:
                hits = [
                    p for p in projects
                    if re.search(rf"(?<!\w){re.escape(p.project_name.lower())}(?!\w)", low)
                ]
                if len(hits) == 1:
                    match = hits[0]
            if match is not None:
                new.project_id, new.project_name = match.id, match.project_name

        # ── Time: a single new start keeps the previous duration ─────────
        if (
            prev.start_time
            and prev.end_time
            and new.start_time
            and new.start_time != prev.start_time
            and (new.end_time is None or new.end_time == prev.end_time)
        ):
            new.end_time = new.start_time + (prev.end_time - prev.start_time)

    # ------------------------------------------------------------------
    # Availability check (inline, not a separate phase)
    # ------------------------------------------------------------------

    async def _check_availability(
        self, state: BookingCreateState, serialized_h, ctx: HandlerContext
    ) -> HandlerResult:
        try:
            lab_ctx = f" for {state.lab_name}" if state.lab_name else ""
            await ctx.emitter.emit(
                f"Checking availability{lab_ctx}\u2026", node="checking"
            )
            start_server = client_naive_to_server_naive(
                state.start_time, ctx.utc_offset_minutes
            )
            end_server = client_naive_to_server_naive(
                state.end_time, ctx.utc_offset_minutes
            )
            is_available = await ctx.booking_service.check_booking_availability(
                AvailabilityCheckRequest(
                    lab_id=state.lab_id, start=start_server, end=end_server
                )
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
            state.phase = "confirming"
            summary = _summary_text(state)
            return HandlerResult(
                messages=[summary],
                choices=CONFIRM_CHOICES,
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        # Not available — find recommendations
        return await self._find_recommendations(state, serialized_h, ctx)

    # ------------------------------------------------------------------
    # Phase: confirming — user says yes/no to the availability summary
    # ------------------------------------------------------------------

    async def _confirm(
        self, message, state: BookingCreateState, history, ctx: HandlerContext
    ) -> HandlerResult:
        has_yes, has_no = parse_confirmation(message)
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")

        # Not a yes/no ("make it 3pm instead", "change the reason to testing",
        # "no, use lab X") → treat it as a correction instead of re-showing the
        # same summary forever.
        is_bare_no = has_no and len(message.split()) <= 2
        if (not has_yes and not has_no) or (has_no and not is_bare_no):
            state.phase = "extracting"
            return await self._extract(message, state, history, ctx)

        if has_yes:
            request = BookingRequest(
                lab_project=state.project_id,
                lab_id=state.lab_id,
                from_date_time=client_naive_to_server_naive(
                    state.start_time, ctx.utc_offset_minutes
                ),
                to_date_time=client_naive_to_server_naive(
                    state.end_time, ctx.utc_offset_minutes
                ),
                booking_reason=state.booking_reason,
            )
            try:
                await ctx.emitter.emit("Creating your booking…", node="confirm:create")
                booking_result = await ctx.booking_service.create_booking(request)
                # Reset phase — handler is complete
                state.phase = "extracting"
                return HandlerResult(
                    messages=[
                        f"Booking confirmed!\n"
                        f"Booking ID: {booking_result.id}\n"
                        f"Lab: {state.lab_name}\n"
                        f"Time: {state.start_time.strftime('%Y-%m-%d %H:%M')} - {state.end_time.strftime('%H:%M')}\n"
                        f"Your booking has been successfully created."
                    ],
                    is_complete=True,
                    last_booking_id=booking_result.id,
                    follow_up=(
                        "Is there anything else I can help you with? "
                        "You can book another lab, update or cancel an existing booking, "
                        "or ask about policies."
                    ),
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            except httpx.HTTPStatusError as e:
                logger.error(
                    "HTTP error creating booking: %s - %s",
                    e.response.status_code,
                    e.response.text,
                )
                msg = self._booking_http_error(e.response.status_code)
                state.phase = "extracting"
                return HandlerResult(
                    messages=[msg],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
            except (httpx.RequestError, Exception) as e:
                logger.error("Error creating booking: %s", e, exc_info=True)
                state.phase = "extracting"
                return HandlerResult(
                    messages=["Network error. Please try again."],
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )

        # bare "no" — user declined
        state.phase = "extracting"
        return HandlerResult(
            messages=[
                "OK, I haven't booked anything. What would you like to change? "
                "(or say 'never mind' to stop)"
            ],
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    # ------------------------------------------------------------------
    # Phase: recommending — slot unavailable, show alternatives
    # ------------------------------------------------------------------

    async def _find_recommendations(
        self, state: BookingCreateState, serialized_h, ctx: HandlerContext
    ) -> HandlerResult:
        """Fetch nearest alternative slots and transition to recommending phase."""
        if not state.lab_id or not state.start_time or not state.end_time:
            return HandlerResult(
                messages=[
                    "I need a lab and time range before I can suggest alternatives."
                ],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        try:
            lab_ctx = f" for {state.lab_name}" if state.lab_name else ""
            await ctx.emitter.emit(
                f"Searching available time slots{lab_ctx}\u2026", node="recommend:fetch"
            )
            start_server = client_naive_to_server_naive(
                state.start_time, ctx.utc_offset_minutes
            )
            end_server = client_naive_to_server_naive(
                state.end_time, ctx.utc_offset_minutes
            )
            nearest_slots = await ctx.booking_service.find_nearest_slots(
                NearestSlotQuery(
                    lab_id=state.lab_id,
                    requested_start=start_server,
                    requested_end=end_server,
                )
            )
        except Exception as e:
            logger.error("Error finding nearest slots: %s", e, exc_info=True)
            return HandlerResult(
                messages=[
                    "Sorry, I couldn't search for alternative slots. Please try a different time."
                ],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        if not nearest_slots:
            return HandlerResult(
                messages=[
                    "Sorry, I couldn't find any available slots matching your duration. Please choose a different time or duration."
                ],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        now = client_now_naive(ctx.utc_offset_minutes)
        # Store slots in client local time (ISO)
        state.recommended_slots = [
            {
                "from": server_naive_to_client_naive(
                    slot.start, ctx.utc_offset_minutes
                ).isoformat(),
                "to": server_naive_to_client_naive(
                    slot.end, ctx.utc_offset_minutes
                ).isoformat(),
            }
            for slot in nearest_slots[:3]
        ]
        state.phase = "recommending"

        choices = [
            _format_recommendation_choice(slot, state.lab_name, now)
            for slot in state.recommended_slots
        ]
        choices.append("Change manually")

        return HandlerResult(
            messages=[
                "Your requested time is not available. Here are the nearest alternatives:"
            ],
            choices=choices,
            updated_state=state.model_dump(mode="json"),
            updated_history=serialized_h,
        )

    async def _recommend(
        self, message, state: BookingCreateState, history, ctx: HandlerContext
    ) -> HandlerResult:
        """Parse the user's slot selection and re-check availability.

        Order: deterministic match (button label with or without the lab
        prefix, "1"/"2"/"the second one", "Change manually") → LLM fallback →
        otherwise treat the message as new booking details ("how about 5pm?")
        instead of re-showing the same buttons forever.

        Previous bug: the buttons were "LAB — Today 14:00 to 16:00" but the
        matcher compared against "Today 14:00 to 16:00", so clicking a button
        often looped on "Please select one of the recommended time slots".
        """
        slots = state.recommended_slots or []
        now = client_now_naive(ctx.utc_offset_minutes)
        serialized_h = ModelMessagesTypeAdapter.dump_python(history, mode="json")

        def _labels(slot: dict[str, str]) -> set[str]:
            plain = format_slot(
                datetime.fromisoformat(slot["from"]),
                datetime.fromisoformat(slot["to"]),
                now,
            )
            full = _format_recommendation_choice(slot, state.lab_name, now)
            return {plain.lower(), full.lower()}

        def _select(slot: dict[str, str]):
            state.start_time = datetime.fromisoformat(slot["from"])
            state.end_time = datetime.fromisoformat(slot["to"])
            state.recommended_slots = None
            return self._check_availability(state, serialized_h, ctx)

        def _manual() -> HandlerResult:
            state.recommended_slots = None
            state.phase = "extracting"
            return HandlerResult(
                messages=["No problem. What date and time would you like instead?"],
                updated_state=state.model_dump(mode="json"),
                updated_history=serialized_h,
            )

        low = message.strip().lower()
        if low in ("change manually", "change", "manual", "manually", "other time", "none"):
            return _manual()
        for slot in slots:
            if low in _labels(slot):
                return await _select(slot)
        idx = _pick_index(message, len(slots))
        if idx is not None:
            return await _select(slots[idx])

        # LLM fallback ("the one tomorrow morning", "the earliest")
        await ctx.emitter.emit("Understanding your choice…", node="recommend:parse")
        try:
            deps = RecommendAgentDeps(
                utc_offset_minutes=ctx.utc_offset_minutes,
                current_state=state,
            )
            result = await run_measured(self._recommend_agent, "booking.recommend", message, deps=deps)
            out = result.output
            choice = (out.user_choice or "").strip().lower()
            if choice:
                # Accept with or without the "LAB — " prefix
                choice_tail = choice.split(" — ")[-1]
                for slot in slots:
                    labels = _labels(slot)
                    if choice in labels or choice_tail in labels:
                        return await _select(slot)
            if not out.gives_new_details and not out.should_continue:
                return _manual()
            if not out.gives_new_details:
                # Still choosing but unclear → re-show the same buttons
                choices = [
                    _format_recommendation_choice(slot, state.lab_name, now)
                    for slot in slots
                ] + ["Change manually"]
                return HandlerResult(
                    messages=[
                        "Sorry, which slot do you mean? Pick one below, type its number, "
                        "or tell me another time."
                    ],
                    choices=choices,
                    updated_state=state.model_dump(mode="json"),
                    updated_history=serialized_h,
                )
        except Exception as e:
            logger.warning("Recommend agent failed: %s", e)

        # The user gave new details ("how about 5pm?") → back to extraction.
        state.recommended_slots = None
        state.phase = "extracting"
        return await self._extract(message, state, history, ctx)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _booking_http_error(status_code: int) -> str:
        if status_code == 409:
            return "This time slot is no longer available. Someone else may have booked it. Please choose a different time."
        if status_code == 400:
            return "The server rejected the booking data. Please review your details and try again."
        return f"Server error ({status_code}). Please try again later."