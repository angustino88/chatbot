"""Update-extract agent — multi-turn partial-update field extraction.

Migrated from app/workflows/booking/agents/update_extract_agent.py.
Changes vs. original:
  - deps type is now UpdateExtractAgentDeps (replaces BookingDeps)
  - inject_state reads ctx.deps.current_state (BookingUpdateState) directly
  - No dependency on app/workflows/
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from app.capabilities.booking.state import BookingUpdateState
from app.handlers.status_emitter import NullStatusEmitter, StatusEmitter
from app.services.lab import LabService
from app.utils.timezone import client_now_naive, server_naive_to_client_naive

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deps
# ---------------------------------------------------------------------------


@dataclass
class UpdateExtractAgentDeps:
    """Runtime context for the update-extract agent."""

    lab_service: LabService
    utc_offset_minutes: int
    current_state: BookingUpdateState
    emitter: StatusEmitter = None
    last_bot_message: Optional[str] = None

    def __post_init__(self):
        if self.emitter is None:
            self.emitter = NullStatusEmitter()


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class UpdateFields(BaseModel):
    """Typed container for the fields the user wants to change.

    A free-form Dict let the model invent keys ("start_time", "lab_name", …)
    that were silently dropped or broke BookingUpdateRequest.
    """

    lab_id: Optional[int] = Field(None, description="New lab ID (from LABS list)")
    lab_project: Optional[int] = Field(
        None, description="New project ID (from PROJECTS list)"
    )
    booking_reason: Optional[str] = Field(None, description="New booking reason")
    from_date_time: Optional[datetime] = Field(
        None, description="New start, ISO YYYY-MM-DDTHH:MM:SS, user's local time"
    )
    to_date_time: Optional[datetime] = Field(
        None, description="New end, ISO YYYY-MM-DDTHH:MM:SS, user's local time"
    )


class UpdateExtractOutput(BaseModel):
    updated_fields: UpdateFields = Field(
        default_factory=UpdateFields,
        description=(
            "Only the fields the user explicitly wants to change in THIS message. "
            "Leave everything else null."
        ),
    )
    is_done: bool = Field(
        False,
        description=(
            "True if the user indicated they are done making changes "
            "(e.g. 'done', 'that\\'s all', 'submit')."
        ),
    )
    clarification_question: Optional[str] = Field(
        None,
        description="A question to ask the user if something is unclear. None if not needed.",
    )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_TIME_RESOLUTION_RULES = """
### TIME RESOLUTION RULES
- The `TIME` value in the CURRENT STATE section below is the **authoritative wall-clock time**
  for this user's session. It is already adjusted for the user's timezone.
- ALL relative time expressions MUST be resolved against this TIME value:
    - "now" → TIME exactly
    - "in N hours" / "from now" / "in N minutes" → TIME + N hours/minutes
    - "tonight" → same calendar day as TIME, evening (ask if ambiguous)
    - "next X hours" → from TIME for X hours forward
    - "tomorrow" → next calendar day relative to TIME
    - "this afternoon" / "this evening" → same calendar day as TIME
- NEVER use your training-time knowledge or any other clock reference.
- If TIME is provided, you MUST derive all extracted `start_time` and `end_time` values
  relative to TIME — not relative to an arbitrary fixed date.
- If a relative expression is ambiguous (e.g., "tonight" without a specific hour), follow
  the existing rules in `### FIELDS THAT CAN BE UPDATED` (ask for clarification).
"""

SYSTEM_INSTRUCTIONS = (
    """
You are a Booking Update Assistant. The user wants to update an existing lab booking.
Your task is to extract ONLY the fields the user explicitly says they want to change.
"""
    + _TIME_RESOLUTION_RULES
    + """
### FIELDS THAT CAN BE UPDATED
- lab_id (int) and lab_project (int): if user wants to change the lab or project
- booking_reason (str): if user wants to change the reason
- from_date_time (ISO format YYYY-MM-DDTHH:MM:SS): if user wants to change the start time
- to_date_time (ISO format YYYY-MM-DDTHH:MM:SS): if user wants to change the end time

### EXTRACTION RULES
1. Only include fields in `updated_fields` that the user EXPLICITLY mentions changing.
   Do NOT include fields the user has not mentioned.
2. Times must be in ISO format (YYYY-MM-DDTHH:MM:SS), in the user's local time (same clock
   as TIME and ORIGINAL BOOKING below). Do not guess ambiguous dates — ask.
   - Relative edits are resolved against the ORIGINAL BOOKING: "1 hour later" / "push it
     back an hour" → shift BOTH start and end by +1h; "make it 2 hours" → keep start, set
     end = start + 2h; "same time tomorrow" → same hours, next day after the original date.
   - If only a new start is given (e.g. "move it to 3pm"), set only from_date_time.
   - A time without a date (e.g. "3pm to 5pm") keeps the ORIGINAL booking date.
3. Recognize stop phrases: "done", "that's all", "that's it", "finish", "submit",
   "proceed", "nothing else", "that's everything" → set is_done=True.
4. If something is unclear, set clarification_question with a specific question.
5. Never auto-fill or infer values not explicitly stated by the user.
6. LAB: use the context database to resolve lab_id. Only set lab_project when the user
   mentions a project. Never invent IDs that are not in the lists.
7. The user may write in English or Vietnamese. Write clarification_question in English.
8. If the message is not about changing the booking (e.g. "hmm", "what?"), return empty
   updated_fields and a short clarification_question.
"""
)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_update_extract_agent(
    model: OpenAIChatModel,
) -> Agent[UpdateExtractAgentDeps, UpdateExtractOutput]:
    """Create and return a configured booking update-extract agent."""
    agent = Agent(
        model=model,
        deps_type=UpdateExtractAgentDeps,
        output_type=UpdateExtractOutput,
        instructions=SYSTEM_INSTRUCTIONS,
        # Deterministic extraction — the default sampling temperature made the
        # same sentence parse differently from one try to the next.
        model_settings={"temperature": 0.0},
        # Gemini (flash-lite) sometimes answers with the tool call written as
        # text ("tool_code\nprint(default_api.final_result(...))") instead of a
        # real tool call. A retry almost always fixes it; 1 was not enough.
        output_retries=3,
    )

    @agent.instructions
    async def inject_context_data(ctx: RunContext[UpdateExtractAgentDeps]) -> str:
        """Inject lab and project lists so the agent can resolve IDs."""
        labs = await ctx.deps.lab_service.get_lab_informations(emitter=ctx.deps.emitter)
        projects = await ctx.deps.lab_service.get_lab_projects(emitter=ctx.deps.emitter)

        lab_list = "\n".join(
            f"ID: {lab.id} | Name: {lab.lab_name} | "
            f"Computer: {lab.computer.computer_name if lab.computer else 'None'}"
            for lab in labs
        )
        project_list = "\n".join(
            f"ID: {p.id} | Name: {p.project_name}" for p in projects
        )

        return (
            f"### CONTEXT DATABASE\n"
            f"**PROJECTS:**\n{project_list}\n\n"
            f"**LABS:**\n{lab_list}\n\n"
        )

    @agent.instructions
    def inject_state(ctx: RunContext[UpdateExtractAgentDeps]) -> str:
        """Inject original booking info and the fields already queued for update."""
        now = client_now_naive(ctx.deps.utc_offset_minutes)
        state = ctx.deps.current_state
        offset = ctx.deps.utc_offset_minutes
        # Originals are stored in server time — show them in the user's clock,
        # the same clock the model must answer in.
        orig_start = (
            server_naive_to_client_naive(state.original_start, offset)
            if state.original_start
            else None
        )
        orig_end = (
            server_naive_to_client_naive(state.original_end, offset)
            if state.original_end
            else None
        )
        original = {
            "label": state.selected_label,
            "lab_id": state.original_lab_id,
            "start_time": orig_start.isoformat() if orig_start else None,
            "end_time": orig_end.isoformat() if orig_end else None,
        }
        last_bot = (ctx.deps.last_bot_message or "")[:400]
        return (
            f"### CURRENT STATE\n"
            f"TIME: {now.isoformat()} ({now.strftime('%A')})\n"
            f"ORIGINAL BOOKING (ID: {state.selected_booking_id}): {original}\n"
            f"FIELDS ALREADY QUEUED FOR UPDATE: {state.update_draft}\n"
            f"LAST BOT MESSAGE (what the user is replying to): <<<{last_bot}>>>\n"
        )

    return agent