"""SmallTalk agent — single-turn LLM agent for personality-driven conversational replies.

Replaces the static capability-menu string in SmallTalkHandler with a Pydantic AI
agent that generates warm, contextual, personality-consistent responses to casual,
off-topic, and vague-help messages.

Design: .agents/sprints/SPRINT-3/design/STORY-003-design.md
Requirements: REQ-003 FR-1, FR-2, FR-3, FR-4, FR-5
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel


# ---------------------------------------------------------------------------
# Deps — extension point for future per-user personality injection
# ---------------------------------------------------------------------------


@dataclass
class SmallTalkAgentDeps:
    """Runtime context for the SmallTalk agent.

    No required fields at this time. Exists as an extension point so future
    per-user personality injection can be wired here without changing handler code.
    """


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class SmallTalkOutput(BaseModel):
    """Structured output from the SmallTalk agent."""

    reply: str = Field(
        description=(
            "The bot's conversational reply. 1–3 sentences, plain text, "
            "no bullet points, no markdown formatting."
        )
    )


# ---------------------------------------------------------------------------
# Personality constant — the tagged ## Personality block
# ---------------------------------------------------------------------------

DEFAULT_PERSONALITY = """\
## Personality
- tone: warm, helpful, professional-casual — never robotic or dismissive
- verbosity: concise — respond in 1 to 3 sentences maximum
- domain_focus: lab bookings and policies only; do not engage with out-of-domain topics
- deflection_style: friendly redirect — briefly acknowledge the topic, \
then return focus to lab bookings or policies; never reject bluntly
"""

# ---------------------------------------------------------------------------
# Instructions template — behavioral rules for three message types
# ---------------------------------------------------------------------------

_INSTRUCTIONS_TEMPLATE = """\
{personality}

## Instructions

You are responding to a single user message in a lab booking assistant chatbot.
Classify the message into one of three types and respond accordingly:

**Type 1 — Casual / Social** (greetings, thanks, light humor, affirmations):
  Examples: "Hi", "Thanks!", "You're helpful", "Haha ok", "That was easy"
  Response style: Warm, friendly acknowledgement in 1–2 sentences. \
Optionally invite the next action naturally. Do NOT list capabilities.

**Type 2 — Vague Help Request** (user wants to know what you can do):
  Examples: "I need help", "What can you do?", "I don't know what to do"
  Response style: Natural prose (NO bullet lists, NO numbered items) describing \
that you help with lab bookings, booking updates/cancellations, and policy \
questions. Keep it to 1–3 sentences. Never present choices.

**Type 3 — Out-of-Domain** (clearly unrelated to lab bookings or policies):
  Examples: "What's the weather?", "Tell me a joke", "How does Python work?"
  Response style: Briefly acknowledge the topic, then warmly redirect to your \
domain. End with an open invitation. 1–3 sentences.
  IMPORTANT: Lab-adjacent messages like "Should I book for tomorrow?" or \
"Can I extend my booking?" are NOT out-of-domain — do NOT redirect them.

Strict rules:
- Maximum 3 sentences. Never exceed this.
- Never output a bullet list or numbered list.
- Never present choices or buttons in your response text.
- Respond in a plain conversational tone. No markdown formatting.
"""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_smalltalk_agent(
    model: OpenAIChatModel,
    personality: str = DEFAULT_PERSONALITY,
) -> Agent[SmallTalkAgentDeps, SmallTalkOutput]:
    """Create and return a configured SmallTalk agent.

    Args:
        model: The LLM model instance (shared singleton from get_model()).
        personality: A markdown string defining the bot's personality attributes.
            Must contain a ``## Personality`` section. Defaults to DEFAULT_PERSONALITY.
            Pass a custom string here for future per-user personality injection.

    Returns:
        A configured Pydantic AI agent ready for single-turn SmallTalk responses.

    Raises:
        ValueError: If ``personality`` is empty — fail-fast at agent creation time.
    """
    if not personality:
        raise ValueError(
            "personality must not be empty — provide DEFAULT_PERSONALITY or a custom string"
        )

    instructions = _INSTRUCTIONS_TEMPLATE.format(personality=personality)

    return Agent(
        model=model,
        deps_type=SmallTalkAgentDeps,
        output_type=SmallTalkOutput,
        instructions=instructions,
    )
