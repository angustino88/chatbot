"""Recommend agent — parses the user's response to alternative slot suggestions.

Migrated from app/workflows/booking/agents/recommend_agent.py.
Changes vs. original:
  - deps type is now RecommendAgentDeps (replaces BookingDeps)
  - inject_state reads ctx.deps.current_state (BookingCreateState) directly
  - No dependency on app/workflows/
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel

from app.capabilities.booking.state import BookingCreateState
from app.capabilities.booking.utils.format_slot import format_slot
from app.utils.timezone import client_now_naive


# ---------------------------------------------------------------------------
# Deps
# ---------------------------------------------------------------------------


@dataclass
class RecommendAgentDeps:
    """Runtime context for the recommend agent (no service calls needed)."""

    utc_offset_minutes: int
    current_state: BookingCreateState


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class RecommendOutput(BaseModel):
    user_choice: Optional[str] = Field(
        None,
        description=(
            "Exact choice string selected by the user "
            "(e.g. 'Today 14:00 to 16:00', 'Tomorrow 09:00 to 11:00'). "
            "None if user chose 'Change manually'."
        ),
    )
    should_continue: bool = Field(
        ...,
        description=(
            "True if the user chose a time slot and we should re-check availability. "
            "False if the user chose 'Change manually' or rejected all slots."
        ),
    )
    gives_new_details: bool = Field(
        False,
        description=(
            "True if, instead of picking a slot, the user gives a new date/time/lab "
            "(e.g. 'how about 5pm?', 'try lab DEMO-C-00969')."
        ),
    )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTION = """
You are a Booking Recommendation Assistant. Your task is to handle the user's response to recommended time slots.

### CONTEXT
The user's originally requested time slot was unavailable. You have presented them with alternative time slots
in human-friendly format (e.g., 'Today 14:00 to 16:00', 'Tomorrow 09:00 to 11:00', 'Wed 14:00 to 16:00').
The user will respond with either:
- An exact string from the recommended choices
- 'Change manually' to decline and manually adjust their booking

### YOUR TASK
1. **Parse the user's choice:**
   - If user sends an exact string from choices: Set `user_choice` to that exact string
   - If user sends 'Change manually': Set `user_choice` to None

2. **Set should_continue:**
   - True if user chose a time slot (we need to check availability again)
   - False if user chose 'Change manually' (go back to extraction for manual changes)

### IMPORTANT
- The user may refer to a choice loosely ("the first one", "tomorrow's", "the 9am one",
  "cái thứ 2"). If it clearly identifies ONE choice, return that choice string exactly as
  listed (without any lab prefix).
- If the user proposes a different time or lab instead, set should_continue=False and
  gives_new_details=True.
- If the user declines all slots / says "change manually" without giving new details,
  set user_choice=None, should_continue=False, gives_new_details=False.
- If it is unclear which choice they mean, set user_choice=None, should_continue=True,
  gives_new_details=False (we will ask again).
"""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_recommend_agent(
    model: OpenAIChatModel,
) -> Agent[RecommendAgentDeps, RecommendOutput]:
    """Create and return a configured booking recommendation agent."""
    agent = Agent(
        model=model,
        deps_type=RecommendAgentDeps,
        output_type=RecommendOutput,
        instructions=SYSTEM_INSTRUCTION,
        model_settings={"temperature": 0.0},
        # Gemini (flash-lite) sometimes answers with the tool call written as
        # text ("tool_code\nprint(default_api.final_result(...))") instead of a
        # real tool call. A retry almost always fixes it; 1 was not enough.
        output_retries=3,
    )

    @agent.instructions
    def inject_state(ctx: RunContext[RecommendAgentDeps]) -> str:
        """Inject current state with recommended slots in human-friendly format."""
        state = ctx.deps.current_state
        now = client_now_naive(ctx.deps.utc_offset_minutes)

        slots_info = ""
        if state.recommended_slots:
            for idx, slot in enumerate(state.recommended_slots, 1):
                formatted = format_slot(
                    datetime.fromisoformat(slot["from"]),
                    datetime.fromisoformat(slot["to"]),
                    now,
                )
                slots_info += f"\nChoice {idx}: {formatted}"

        return (
            f"### CURRENT STATE\n"
            f"TIME: {now.isoformat()} ({now.strftime('%A')})\n"
            f"\nCURRENT BOOKING STATE:\n"
            f"Original request: {state.start_time} to {state.end_time}\n"
            f"Project: {state.project_name} (ID: {state.project_id})\n"
            f"Lab: {state.lab_name} (ID: {state.lab_id})\n"
            f"Reason: {state.booking_reason}\n"
            f"\nRECOMMENDED SLOT CHOICES:{slots_info}\n"
            f"Plus final choice: 'Change manually'\n"
            f"\nUser must select exact string from choices above.\n"
            f"Full state JSON: {state.model_dump_json(exclude_none=True)}"
        )

    return agent