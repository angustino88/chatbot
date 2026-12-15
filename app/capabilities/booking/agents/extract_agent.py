"""Extract agent — slot-filling LLM agent for the create-booking flow.

Migrated from app/workflows/booking/agents/extract_agent.py.
Changes vs. original:
  - deps type is now ExtractAgentDeps (replaces BookingDeps)
  - ExtractOutput.current_booking is now BookingCreateState (replaces BookingDraft)
  - inject_state reads ctx.deps.current_state directly
  - No dependency on app/workflows/
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Set

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from rapidfuzz import fuzz, process, utils

from app.capabilities.booking.state import BookingCreateState
from app.handlers.status_emitter import NullStatusEmitter, StatusEmitter
from app.schemas.lab import LabInformation
from app.services.lab import LabService
from app.utils.timezone import client_now_naive

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deps — injected into every agent tool / instruction call
# ---------------------------------------------------------------------------


@dataclass
class ExtractAgentDeps:
    """Runtime context passed to the extract agent."""

    lab_service: LabService
    utc_offset_minutes: int
    current_state: BookingCreateState
    emitter: StatusEmitter = None  # set after field init
    # The bot's previous message (incl. handler-generated questions that are
    # NOT in the LLM history, e.g. "Bookings must be at least 30 minutes").
    last_bot_message: Optional[str] = None

    # ── Filled by inject_context_data during the run; read by the handler ──
    labs: list[LabInformation] = field(default_factory=list)
    lab_query: Optional[str] = None
    lab_query_explicit: bool = False  # True when found after "lab"/"computer"
    # [{"id": int, "name": str, "matched": str, "score": float}], best first
    lab_candidates: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.emitter is None:
            self.emitter = NullStatusEmitter()


# ---------------------------------------------------------------------------
# Lab query extraction — fuzzy-match the lab token, not the whole sentence
# ---------------------------------------------------------------------------

_LAB_KEYWORD_RE = re.compile(
    r"\b(?:lab|labs|computer|pc|machine)\s+([A-Za-z0-9][\w\-]*)", re.IGNORECASE
)
_STOPWORDS = {
    "a", "an", "the", "i", "me", "my", "to", "for", "on", "at", "in", "from",
    "please", "want", "would", "like", "need", "can", "book", "booking",
    "reserve", "lab", "labs", "computer", "pc", "use", "project", "with",
}


_TIME_TOKEN_RE = re.compile(
    r"\d{1,2}(?:[:h]\d{2})?(?:am|pm|h)?|\d{1,4}|\d{1,2}(?:st|nd|rd|th)",
    re.IGNORECASE,
)


def extract_lab_query(message: str) -> tuple[str, bool]:
    """Return (query, explicit) — the part of the message that names a lab.

    "book lab mcp3" -> ("mcp3", True). Falls back to the message minus
    booking stopwords when no "lab X" / "computer X" phrase is present.
    """
    for m in _LAB_KEYWORD_RE.finditer(message or ""):
        token = m.group(1)
        if token.lower() not in _STOPWORDS:
            return token, True
    tokens = [
        t for t in re.findall(r"[\w\-]+", message or "")
        if t.lower() not in _STOPWORDS
        and t.strip("-")
        and not _TIME_TOKEN_RE.fullmatch(t)
    ]
    # Prefer code-like tokens (contain a digit, length >= 3: "DEMO-C-00968",
    # "RLAB_20", "mcp3"). Time/date fragments ("2pm", "14:00", "15/11") are
    # not lab names and must not be fuzzy-matched against lab codes.
    code_like = [
        t for t in tokens
        if len(t) >= 3
        and re.search(r"\d", t)
        and not _TIME_TOKEN_RE.fullmatch(t)
    ]
    if code_like:
        return " ".join(code_like), False
    return " ".join(tokens), False


def find_lab_candidates(
    query: str, labs: list[LabInformation], limit: int = 5, cutoff: float = 60
) -> list[dict[str, Any]]:
    """Match lab, computer, and sample names, returning one row per lab."""
    if not query:
        return []

    normalized_query = utils.default_process(query)
    # 1–2 character queries ("2", "a") fuzzy/substring-match almost every lab
    # code and produced bogus "I found several labs matching '2'".
    if len(normalized_query.replace(" ", "")) < 3:
        return []
    entries: list[tuple[str, LabInformation]] = []
    for lab in labs:
        entries.append((lab.lab_name, lab))
        if lab.computer and lab.computer.computer_name:
            entries.append((lab.computer.computer_name, lab))
        entries.extend((sample_name, lab) for sample_name in lab.get_sample_names())

    # A partial family code such as "sim7" should return every matching lab,
    # even when fuzzy scoring would omit some duplicate substring matches.
    substring_matches: list[dict[str, Any]] = []
    seen: set[int] = set()
    # Substring matching on 1–2 character queries ("2", "a") matches almost
    # every lab code and produced bogus "I found several labs matching '2'".
    if normalized_query and len(normalized_query) >= 3:
        for key, lab in entries:
            normalized_key = utils.default_process(key)
            if normalized_query in normalized_key and lab.id not in seen:
                seen.add(lab.id)
                substring_matches.append(
                    {
                        "id": lab.id,
                        "name": lab.lab_name,
                        "matched": key,
                        "score": 100.0 if normalized_query == normalized_key else 90.0,
                    }
                )

    keys: dict[str, LabInformation] = dict(entries)
    matches = process.extract(
        query,
        list(keys),
        scorer=fuzz.WRatio,
        limit=limit * 2,
        score_cutoff=cutoff,
        processor=utils.default_process,
    )
    out = substring_matches
    for key, score, _ in matches:
        lab = keys[key]
        if lab.id in seen:
            continue
        seen.add(lab.id)
        out.append({"id": lab.id, "name": lab.lab_name, "matched": key, "score": score})
        if len(out) >= limit:
            break
    return out[:limit]


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


class ExtractOutput(BaseModel):
    """What the extract agent returns each turn."""

    current_booking: BookingCreateState
    clarification_question: Optional[str] = Field(
        None,
        description=(
            "A polite question to ask the user if fields are missing or unclear, "
            "or if confirmation / selection from multiple options is needed. "
            "None if no question is needed."
        ),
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
    - "for N hours from now" / "for the next N hours" → start = TIME, end = TIME + N hours
    - "tonight" → same calendar day as TIME, evening (ask if ambiguous)
    - "next X hours" → from TIME for X hours forward
    - "tomorrow" → next calendar day relative to TIME
    - "this afternoon" / "this evening" → same calendar day as TIME
- NEVER use your training-time knowledge or any other clock reference.
- If TIME is provided, you MUST derive all extracted `start_time` and `end_time` values
  relative to TIME — not relative to an arbitrary fixed date.
- CRITICAL OVERRIDE: This TIME rule applies regardless of the success or failure of any
  other extraction (lab, project, sample, computer). Even if lab_id is unresolved, you
  MUST still resolve relative time expressions using the injected TIME.
- If a relative expression is ambiguous (e.g., "tonight" without a specific hour), follow
  the existing rules in `### DATA EXTRACTION RULES` (ask for clarification).
"""

SYSTEM_INSTRUCTIONS = (
    """
You are a Booking Extraction Assistant. Your task is to extract booking details from the user's message.
"""
    + _TIME_RESOLUTION_RULES
    + """
### DATA EXTRACTION RULES
- LAB and PROJECT: Always extract BOTH ID and NAME from the provided lists. (e.g., if user says 'Alpha',
  set project_id=1 AND project_name='ALPHA').
- TIME:
    - Extract start_time and end_time in ISO format (YYYY-MM-DDTHH:MM:SS). Ensure start_time is before end_time.
    - If user says 'tomorrow' or any ambiguous date of week without a specific time, DO NOT guess 00:00-23:59.
      Leave times NULL and ask for clarification start time and end time.
- REASON: The 'booking_reason' must be explicitly stated by the user (e.g., 'debugging', 'unit test').
    - **NEVER** copy the Project Name into the reason.
    - If the user has not explicitly stated a reason, you MUST set booking_reason to null. Do not guess.
    - Do not auto generate reason if user not explicitly asked for.
- COMPUTER: if user mentions a specific computer name (e.g., 'I want to use computer DEMO-C-007C1') and the
  user's message does not indicate a specific lab, look up the lab containing that computer and set
  lab_id and lab_name accordingly.

### COMPUTER DISAMBIGUATION
- When matching a user-mentioned computer name against the LABS context database:
  - If you find exactly one high-confidence match: set lab_id and lab_name, proceed normally.
  - If you find multiple similarly close matches: set lab_id and lab_name to null and set
    clarification_question listing the candidates. Example:
    "I found multiple labs with matching computers: DEMO-C-00968 (Computer: LAB-PC-01) and DEMO-C-00969
    (Computer: LAB-PC-02). Which one did you mean?"
  - If you find zero plausible matches (the computer name is unrecognised):
      • Set lab_id and lab_name to null.
      • Set clarification_question to: "I couldn't find a computer called '{computer_input}'.
        Please specify the lab directly (e.g., 'lab DEMO-C-007C1') or check the computer name."
        where '{computer_input}' is replaced with whatever the user said.
      • MUST NOT ask a generic "Which lab?" without referencing the user's original computer input.
      • MUST still extract start_time and end_time from the same message using the injected TIME —
        do NOT discard time information because the lab is unresolved.
- SAMPLE: if user mentions a specific sample name (e.g., 'I want to use sample DEMO_SAMPLE_15') and the user's
  message does not indicate a specific lab or computer:
    - Use the `get_correct_sample_name` tool to find the closest valid sample names.
    - If multiple possible matches are found, ask a clarification question to have the user specify which
      sample they meant.
    - If a single high-confidence match is found, call the `get_labs_by_sample` tool to find labs
      containing that sample.
    - If multiple labs are found, ask a clarification question to have the user specify which lab they meant.
    - If a single lab is found, set lab_id and lab_name accordingly.

### DURATION / PARTIAL TIME RULES
- "for 2 hours" with a known start → end_time = start_time + 2h.
- Hours without am/pm: 1–6 → afternoon (13:00–18:00), 7–11 → morning, 12 → noon
  (e.g. "from 2 to 4" = 14:00-16:00, "9 to 11" = 09:00-11:00), unless the user says otherwise.
- A time without a date keeps the date already in STATE; if STATE has no date, use today
  if that time is still in the future, otherwise ask.
- A date without a time (e.g. "tomorrow") → keep start_time/end_time null and ask for times.
- The user may write in Vietnamese (e.g. "mai" = tomorrow, "chiều" = afternoon,
  "sáng" = morning, "từ 2h đến 4h chiều" = 14:00-16:00). Always reply in English.

### SLOT PERSISTENCE RULES
- CURRENT STATE (from the STATE section injected below) reflects slots already confirmed by the user in
  previous turns.
- If a field in CURRENT STATE is already non-null, you MUST NOT ask for it again.
- If a field in CURRENT STATE is already non-null and the user's current message does NOT provide a new
  value for it, you MUST preserve the existing value in current_booking — do NOT set it to null.
- If the user explicitly provides a correction for a field (e.g., 'Actually change the time to 3-5 PM'),
  you MUST update that field with the corrected value. Corrections are allowed; proactive re-asking is not.
- Your clarification_question MUST NOT ask for any slot that is already non-null in CURRENT STATE.

### COMPLETION RULE
- If current_booking has no missing required fields (project_id, lab_id, start_time, end_time, and
  booking_reason are all non-null), you MUST set clarification_question to null.
  Do not ask any confirmation or summary question when all slots are already filled.

### LAB AND PROJECT DISAMBIGUATION
- When matching the user's lab or project name against the CONTEXT DATABASE:
  - The FUZZY CANDIDATES section contains at most 4 labs and 4 projects ordered from highest to lowest
    fuzzy-match score for the user's current message. Use those candidates for partial, approximate, or
    duplicated names. Do not repeatedly call tools to search labs or projects.
  - If you find exactly one high-confidence match (clearly the best candidate), set the ID and NAME.
  - If you find 2 or more possible matches that are similarly close in name (e.g., 'DEMO-C-001' matching
    both 'DEMO-C-0010' and 'DEMO-C-00115'), you MUST:
      • Set lab_id and lab_name (or project_id and project_name) to null.
      • Set clarification_question to list the returned candidate names, in their returned order, so the
        frontend can display them as selectable choices. Never list more than 4 candidates.
      Example: "I found multiple matching labs: DEMO-C-00968 (Computer: LAB-PC-01) and DEMO-C-00969
      (Computer: LAB-PC-02). Which one did you mean?"
  - You MUST NOT silently pick one candidate when multiple are similarly plausible.
  - You MUST NOT fabricate or guess a lab_id or project_id that is not present in the CONTEXT DATABASE.
  - If your fuzzy matching finds **zero** plausible matches for the user's stated lab code or name:
      • Set lab_id and lab_name to null.
      • Set clarification_question to acknowledge the unrecognised input. Use this pattern:
        "I couldn't find a lab matching '{user_code}'. Could you check the code and try again?"
        where '{user_code}' is replaced with whatever the user said.
      • MUST NOT ask a generic disambiguation question without referencing the user's original input.
"""
)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_extract_agent(
    model: OpenAIChatModel,
) -> Agent[ExtractAgentDeps, ExtractOutput]:
    """Create and return a configured booking extract agent."""
    agent = Agent(
        model=model,
        deps_type=ExtractAgentDeps,
        output_type=ExtractOutput,
        instructions=SYSTEM_INSTRUCTIONS,
        # temperature 0 → the same sentence is parsed the same way every time
        # (default sampling was a major source of "sometimes smart, sometimes dumb").
        model_settings={"temperature": 0.0},
        # Gemini (flash-lite) sometimes answers with the tool call written as
        # text ("tool_code\nprint(default_api.final_result(...))") instead of a
        # real tool call. A retry almost always fixes it; 1 was not enough.
        output_retries=3,
    )

    @agent.instructions
    async def inject_context_data(ctx: RunContext[ExtractAgentDeps]) -> str:
        """Inject lab and project lists so the agent can match names to IDs."""
        labs = await ctx.deps.lab_service.get_lab_informations(emitter=ctx.deps.emitter)
        projects = await ctx.deps.lab_service.get_lab_projects(emitter=ctx.deps.emitter)

        lab_list = "\n".join(
          f"ID: {lab.id} | Name: {lab.lab_name} | "
          f"Computer: {lab.computer.computer_name if lab.computer else 'None'} | "
          f"Samples: {', '.join(lab.get_sample_names()) or 'None'}"
          for lab in labs
        )
        project_list = "\n".join(
            f"ID: {p.id} | Name: {p.project_name}" for p in projects
        )
        project_names = {project.project_name: project for project in projects}

        # Lab fuzzy match runs on the extracted lab token, not the whole
        # sentence ("book lab mcp3" -> "mcp3"), and also covers computer names.
        prompt_text = ctx.prompt if isinstance(ctx.prompt, str) else ""
        lab_query, explicit = extract_lab_query(prompt_text)
        candidates = find_lab_candidates(lab_query, labs)
        ctx.deps.labs = labs
        ctx.deps.lab_query = lab_query
        ctx.deps.lab_query_explicit = explicit
        ctx.deps.lab_candidates = candidates

        project_matches = process.extract(
          ctx.prompt,
          list(project_names),
          scorer=fuzz.WRatio,
          limit=10,
          score_cutoff=60,
          processor=utils.default_process,
        )
        fuzzy_labs = "\n".join(
          f"ID: {c['id']} | Name: {c['name']} | Matched: {c['matched']} | Score: {c['score']:.0f}"
          for c in candidates
        ) or "None"
        fuzzy_projects = "\n".join(
          f"ID: {project_names[name].id} | Name: {name} | Score: {score:.0f}"
          for name, score, _ in project_matches
        ) or "None"

        return (
            f"### CONTEXT DATABASE\n"
            f"**PROJECTS:**\n{project_list}\n\n"
          f"**LABS:**\n{lab_list}\n\n"
          f"### FUZZY CANDIDATES FOR CURRENT MESSAGE\n"
          f"**PROJECTS:**\n{fuzzy_projects}\n\n"
          f"**LABS:**\n{fuzzy_labs}\n\n"
        )

    @agent.instructions
    def inject_state(ctx: RunContext[ExtractAgentDeps]) -> str:
        """Inject the current extraction state and wall-clock time."""
        now = client_now_naive(ctx.deps.utc_offset_minutes)
        state = ctx.deps.current_state
        slots = state.model_dump(
            mode="json",
            exclude_none=True,
            exclude={"phase", "recommended_slots", "pending_lab_ids"},
        )
        last_bot = (ctx.deps.last_bot_message or "")[:400]
        return (
            f"### CURRENT STATE\n"
            f"TIME: {now.isoformat()} ({now.strftime('%A')})\n"
            f"STATE: {slots}\n"
            f"MISSING: {state.missing_fields}\n"
            f"LAST BOT MESSAGE (what the user is replying to): <<<{last_bot}>>>\n"
            f"Interpret a short reply (e.g. '3pm', '2 hours', 'Alpha', 'testing') as the "
            f"answer to the LAST BOT MESSAGE / the first MISSING field.\n"
        )

    @agent.tool
    async def get_labs_by_sample(
        ctx: RunContext[ExtractAgentDeps],
        sample_name: str,
    ) -> List[LabInformation]:
        """Find labs that contain the specified sample."""
        await ctx.deps.emitter.emit(
            "Looking up labs by sample…", node="tool:get_labs_by_sample"
        )
        labs = await ctx.deps.lab_service.get_lab_informations(emitter=None)
        target = sample_name.lower() if sample_name else None
        if not target:
            return labs
        return [
            lab for lab in labs if target in {s.lower() for s in lab.get_sample_names()}
        ]

    @agent.tool
    async def get_correct_sample_name(
        ctx: RunContext[ExtractAgentDeps],
        query: str,
    ) -> Optional[List[str]]:
        """Suggest the closest valid sample names using fuzzy matching."""
        await ctx.deps.emitter.emit(
            "Matching sample name…", node="tool:get_correct_sample_name"
        )
        labs = await ctx.deps.lab_service.get_lab_informations(emitter=None)
        valid_samples: Set[str] = set()
        for lab in labs:
            valid_samples.update(lab.get_sample_names())

        results = process.extract(
            query,
            list(valid_samples),
            scorer=fuzz.WRatio,
            limit=10,
            score_cutoff=60,
            processor=utils.default_process,
        )
        logger.debug("Fuzzy matching results for '%s': %s", query, results)

        has_high_match = any(score >= 85 for _, score, _ in results)
        candidates = [
            name
            for name, score, _ in results
            if score >= 85 or (score >= 60 and not has_high_match)
        ]
        logger.debug("Sample matching candidates for '%s': %s", query, candidates)
        return candidates if candidates else None

    return agent