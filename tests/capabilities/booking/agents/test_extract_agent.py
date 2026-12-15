"""Tests for extract agent SYSTEM_INSTRUCTIONS additions — TASK-010

Design: .agents/sprints/SPRINT-2/design/STORY-002-design-task010.md
Requirements: REQ-002 FR-4, FR-6, FR-7
"""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai import RunContext

from app.capabilities.base import HandlerResult
from app.capabilities.booking.agents.extract_agent import (
    SYSTEM_INSTRUCTIONS,
    ExtractOutput,
    find_lab_candidates,
)
from app.capabilities.booking.create import BookingCreateHandler, _SLOT_QUESTIONS
from app.capabilities.booking.state import BookingCreateState
from app.schemas.lab import Computer, LabEquipment, LabInformation, Sample


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    ctx.utc_offset_minutes = 420
    ctx.settings = MagicMock()
    ctx.settings.MAX_BOOKING_DURATION_MINUTES = 720
    ctx.settings.MIN_BOOKING_DURATION_MINUTES = 30
    ctx.lab_service = AsyncMock()
    ctx.booking_service = AsyncMock()
    return ctx


def _make_run_result(output: ExtractOutput) -> MagicMock:
    """Build a minimal mock result as returned by agent.run()."""
    result = MagicMock()
    result.output = output
    result.new_messages.return_value = []
    return result


def _state(
    lab_id: int = None,
    project_id: int = None,
    lab_name: str = None,
    project_name: str = None,
    start_time: datetime = None,
    end_time: datetime = None,
    booking_reason: str = None,
) -> BookingCreateState:
    return BookingCreateState(
        lab_id=lab_id,
        project_id=project_id,
        lab_name=lab_name,
        project_name=project_name,
        start_time=start_time,
        end_time=end_time,
        booking_reason=booking_reason,
        phase="extracting",
    )


def test_find_lab_candidates_prioritizes_all_duplicate_substring_matches():
    """A family code matches lab, computer, and sample names before fuzzy hits."""
    labs = [
        LabInformation(
            id=1,
            lab_name="RLAB_01",
            computer=Computer(computer_name="SIM7-A"),
        ),
        LabInformation(
            id=2,
            lab_name="SIM7 Validation Lab",
            computer=Computer(computer_name="DEMO-C-002PC"),
        ),
        LabInformation(
            id=3,
            lab_name="RLAB_03",
            computer=Computer(computer_name="DEMO-C-003PC"),
            lab_equipment=LabEquipment(
                samples_list=[Sample(name="SIM7_TRIAL_A_MODE15")]
            ),
        ),
        LabInformation(
            id=4,
            lab_name="RLAB_04",
            computer=Computer(computer_name="DEMO-C-008PC"),
        ),
    ]

    candidates = find_lab_candidates("sim7", labs)

    assert [candidate["id"] for candidate in candidates[:3]] == [1, 2, 3]
    assert all(candidate["score"] == 90 for candidate in candidates[:3])
    assert candidates[0]["matched"] == "SIM7-A"
    assert candidates[2]["matched"] == "SIM7_TRIAL_A_MODE15"


def test_find_lab_candidates_scores_exact_match_as_100():
    """An exact normalized value scores 100 while a substring scores 90."""
    labs = [
        LabInformation(
            id=1,
            lab_name="SIM7",
            computer=Computer(computer_name="PC-01"),
        ),
        LabInformation(
            id=2,
            lab_name="SIM7 Validation Lab",
            computer=Computer(computer_name="PC-02"),
        ),
    ]

    candidates = find_lab_candidates("sim7", labs)

    assert candidates[0]["id"] == 1
    assert candidates[0]["score"] == 100
    assert candidates[1]["id"] == 2
    assert candidates[1]["score"] == 90


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def handler():
    """BookingCreateHandler with agent factories patched out to avoid LLM init."""
    with (
        patch("app.capabilities.booking.create.create_extract_agent") as mock_ext,
        patch("app.capabilities.booking.create.create_recommend_agent") as mock_rec,
    ):
        mock_ext.return_value = MagicMock()
        mock_rec.return_value = MagicMock()
        h = BookingCreateHandler(model=None)
        yield h


# ---------------------------------------------------------------------------
# TestExtractAgentSystemPromptRules — static inspection, no LLM needed
# ---------------------------------------------------------------------------


class TestExtractAgentSystemPromptRules:
    """Verify the three new rule sections are present in SYSTEM_INSTRUCTIONS."""

    def test_system_instructions_contain_slot_persistence_rule(self):
        assert "SLOT PERSISTENCE" in SYSTEM_INSTRUCTIONS
        assert "non-null" in SYSTEM_INSTRUCTIONS

    def test_system_instructions_contain_completion_rule(self):
        assert "COMPLETION RULE" in SYSTEM_INSTRUCTIONS
        assert "clarification_question to null" in SYSTEM_INSTRUCTIONS

    def test_system_instructions_contain_disambiguation_rule(self):
        assert "DISAMBIGUATION" in SYSTEM_INSTRUCTIONS
        assert "clarification_question" in SYSTEM_INSTRUCTIONS

    def test_system_instructions_do_not_lose_existing_data_extraction_rules(self):
        """Existing rules must be unchanged — no regression."""
        assert "DATA EXTRACTION RULES" in SYSTEM_INSTRUCTIONS
        assert "REASON" in SYSTEM_INSTRUCTIONS
        assert "SAMPLE" in SYSTEM_INSTRUCTIONS
        assert "NEVER" in SYSTEM_INSTRUCTIONS  # "NEVER copy the Project Name"


@pytest.mark.asyncio
async def test_context_includes_sample_names_for_sample_sku_detection():
    """Sample SKUs must be visible to the agent before it decides to use sample tools."""
    from app.capabilities.booking.agents.extract_agent import create_extract_agent

    lab_service = AsyncMock()
    lab_service.get_lab_informations.return_value = [
        LabInformation(
            id=1,
            lab_name="DEMO-C-00968",
            computer=Computer(computer_name="LAB-PC-01"),
            lab_equipment=LabEquipment(samples_list=[Sample(name="DEMO_SAMPLE_15")]),
        )
    ]
    lab_service.get_lab_projects.return_value = []

    agent = create_extract_agent(model=MagicMock())
    deps = MagicMock(
        lab_service=lab_service,
        utc_offset_minutes=0,
        current_state=BookingCreateState(),
        emitter=MagicMock(),
    )
    instructions = await agent._instructions.evaluate(RunContext(deps=deps))

    assert "Samples: DEMO_SAMPLE_15" in instructions


# ---------------------------------------------------------------------------
# TestExtractAgentBehaviorMocked — behavior via mocked _extract_agent.run()
# ---------------------------------------------------------------------------


class TestExtractAgentBehaviorMocked:
    """Verify _extract() routing with mock LLM responses.

    Tests mock _extract_agent.run() via the `handler` fixture (no real LLM),
    then assert BookingCreateHandler._extract() processes the output correctly.
    """

    @pytest.mark.asyncio
    async def test_should_preserve_already_set_lab_id_when_not_mentioned(self, handler):
        """FR-4/FR-6: LLM returns same lab_id — state preserved."""
        ctx = _make_ctx()
        initial_state = _state(lab_id=1, lab_name="DEMO-C-00968")
        llm_output = ExtractOutput(
            current_booking=_state(lab_id=1, lab_name="DEMO-C-00968"),
            clarification_question="Which project are you using?",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract("for Alpha", initial_state, [], ctx)

        assert result.updated_state["lab_id"] == 1
        assert result.updated_state["lab_name"] == "DEMO-C-00968"

    @pytest.mark.asyncio
    async def test_should_preserve_already_set_project_when_not_mentioned(
        self, handler
    ):
        """FR-4: project already in state, new message only adds time."""
        ctx = _make_ctx()
        initial_state = _state(project_id=5, project_name="ALPHA")
        llm_output = ExtractOutput(
            current_booking=_state(project_id=5, project_name="ALPHA"),
            clarification_question="Which lab would you like?",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract("tomorrow 2-4 PM", initial_state, [], ctx)

        assert result.updated_state["project_id"] == 5

    @pytest.mark.asyncio
    async def test_should_not_produce_clarification_for_already_set_slots(
        self, handler
    ):
        """FR-6: when LLM returns clarification_question=None for filled state, goes to availability."""
        ctx = _make_ctx()
        # Far-future dates bypass the 'start_time < now' guard
        full_state = _state(
            lab_id=1,
            lab_name="DEMO-C-00968",
            project_id=5,
            project_name="ALPHA",
            start_time=datetime(2035, 3, 26, 14, 0),
            end_time=datetime(2035, 3, 26, 16, 0),
            booking_reason="debugging",
        )
        llm_output = ExtractOutput(
            current_booking=full_state, clarification_question=None
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        avail_result = HandlerResult(
            messages=["Please confirm your booking"],
            choices=["Confirm", "Edit", "Cancel"],
            is_complete=False,
            updated_state=full_state.model_dump(mode="json"),
            updated_history=[],
        )
        with patch.object(
            handler, "_check_availability", new=AsyncMock(return_value=avail_result)
        ):
            result = await handler._extract("debugging", full_state, [], ctx)

        assert "confirm" in result.messages[0].lower() or result.choices is not None

    @pytest.mark.asyncio
    async def test_should_allow_correction_of_previously_set_slot(self, handler):
        """FR-4: LLM returns updated start_time when user corrects it."""
        ctx = _make_ctx()
        initial_state = _state(
            start_time=datetime(2035, 3, 26, 14, 0),
            end_time=datetime(2035, 3, 26, 16, 0),
        )
        corrected_start = datetime(2035, 3, 26, 15, 0)
        corrected_end = datetime(2035, 3, 26, 17, 0)
        llm_output = ExtractOutput(
            current_booking=_state(start_time=corrected_start, end_time=corrected_end),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract(
            "Actually change to 3-5 PM", initial_state, [], ctx
        )

        assert result.updated_state["start_time"] == corrected_start.isoformat()

    @pytest.mark.asyncio
    async def test_should_set_lab_to_null_and_ask_when_ambiguous_lab_name(
        self, handler
    ):
        """FR-7: LLM returns lab_id=None + clarification question for ambiguous lab."""
        ctx = _make_ctx()
        llm_output = ExtractOutput(
            current_booking=_state(lab_id=None, lab_name=None),
            clarification_question="I found multiple matching labs: DEMO-C-001 and DEMO-C-0010. Which one?",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract("DEMO-C-001", BookingCreateState(), [], ctx)

        assert result.updated_state["lab_id"] is None
        assert "DEMO-C-001" in result.messages[0]

    @pytest.mark.asyncio
    async def test_should_reject_llm_lab_guess_when_candidates_are_ambiguous(
        self, handler
    ):
        """Multiple deterministic matches must require an explicit user selection."""
        ctx = _make_ctx()
        ctx.lab_service.get_lab_informations.return_value = [
            LabInformation(
                id=21,
                lab_name="VLAB_01",
                computer=Computer(computer_name="PC-01"),
                lab_equipment=LabEquipment(
                    samples_list=[Sample(name="SIM7_TRIAL_B-DEMO_MODE30")]
                ),
            ),
            LabInformation(
                id=24,
                lab_name="VLAB_04",
                computer=Computer(computer_name="PC-04"),
                lab_equipment=LabEquipment(
                    samples_list=[Sample(name="SIM7_TRIAL_A_MODE15")]
                ),
            ),
        ]
        llm_output = ExtractOutput(
            current_booking=_state(lab_id=21, lab_name="VLAB_01"),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        async def populate_candidates(message, *, deps, message_history):
            deps.labs = await ctx.lab_service.get_lab_informations()
            deps.lab_query = "sim7"
            deps.lab_query_explicit = True
            deps.lab_candidates = find_lab_candidates("sim7", deps.labs)
            return _make_run_result(llm_output)

        handler._extract_agent.run = AsyncMock(side_effect=populate_candidates)

        result = await handler._extract("book lab sim7", BookingCreateState(), [], ctx)

        assert result.updated_state["lab_id"] is None
        assert result.updated_state["lab_name"] is None
        assert result.choices == ["VLAB_01 - PC-01", "VLAB_04 - PC-04"]

    @pytest.mark.asyncio
    async def test_should_select_unique_exact_candidate_over_fuzzy_candidates(
        self, handler
    ):
        """A single score-100 match wins without showing lower-score choices."""
        ctx = _make_ctx()
        exact_lab = LabInformation(
            id=6,
            lab_name="RLAB_06",
            computer=Computer(computer_name="DEMO-C-00968"),
        )
        fuzzy_lab = LabInformation(
            id=3,
            lab_name="RLAB_03",
            computer=Computer(computer_name="DEMO-C-00969"),
        )
        full_state = _state(
            project_id=1,
            project_name="ALPHA",
            lab_id=6,
            lab_name="RLAB_06",
            start_time=datetime(2035, 3, 26, 14, 0),
            end_time=datetime(2035, 3, 26, 16, 0),
            booking_reason="debugging",
        )
        llm_output = ExtractOutput(
            current_booking=full_state, clarification_question=None
        )

        async def populate_candidates(message, *, deps, message_history):
            deps.labs = [exact_lab, fuzzy_lab]
            deps.lab_query = "DEMO-C-00968"
            deps.lab_query_explicit = True
            deps.lab_candidates = [
                {
                    "id": 6,
                    "name": "RLAB_06",
                    "matched": "DEMO-C-00968",
                    "score": 100.0,
                },
                {
                    "id": 3,
                    "name": "RLAB_03",
                    "matched": "DEMO-C-00969",
                    "score": 90.0,
                },
            ]
            return _make_run_result(llm_output)

        handler._extract_agent.run = AsyncMock(side_effect=populate_candidates)
        expected = HandlerResult(
            messages=["Please confirm"],
            choices=["Confirm", "Edit", "Cancel"],
            updated_state=full_state.model_dump(mode="json"),
            updated_history=[],
        )

        with patch.object(
            handler, "_check_availability", new=AsyncMock(return_value=expected)
        ):
            result = await handler._extract(
                "book lab DEMO-C-00968", BookingCreateState(), [], ctx
            )

        assert result.messages == ["Please confirm"]
        assert result.updated_state["lab_id"] == 6
        assert result.updated_state["lab_name"] == "RLAB_06"

    @pytest.mark.asyncio
    async def test_should_resolve_selected_lab_and_computer_choice(self, handler):
        """The composite choice label must resolve to its lab deterministically."""
        ctx = _make_ctx()
        lab = LabInformation(
            id=21,
            lab_name="VLAB_01",
            computer=Computer(computer_name="PC-01"),
        )
        llm_output = ExtractOutput(
            current_booking=_state(), clarification_question=None
        )

        async def populate_labs(message, *, deps, message_history):
            deps.labs = [lab]
            deps.lab_query = "VLAB_01"
            return _make_run_result(llm_output)

        handler._extract_agent.run = AsyncMock(side_effect=populate_labs)

        result = await handler._extract(
            "VLAB_01 - PC-01", BookingCreateState(), [], ctx
        )

        assert result.updated_state["lab_id"] == 21
        assert result.updated_state["lab_name"] == "VLAB_01"

    @pytest.mark.asyncio
    async def test_should_set_project_to_null_and_ask_when_ambiguous_project_name(
        self, handler
    ):
        """FR-7: LLM returns project_id=None + clarification for ambiguous project."""
        ctx = _make_ctx()
        llm_output = ExtractOutput(
            current_booking=_state(project_id=None, project_name=None),
            clarification_question="Did you mean project ALPHA or ALPHA_TEST?",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract("Alpha", BookingCreateState(), [], ctx)

        assert result.updated_state["project_id"] is None
        assert "ALPHA" in result.messages[0]

    @pytest.mark.asyncio
    async def test_should_set_clarification_to_null_when_all_slots_filled_in_single_msg(
        self, handler
    ):
        """FR-3/FR-6: single full-slot message → no clarification question, goes straight to confirm."""
        ctx = _make_ctx()
        full_state = _state(
            lab_id=1,
            lab_name="DEMO-C-00968",
            project_id=5,
            project_name="ALPHA",
            start_time=datetime(2035, 3, 26, 14, 0),
            end_time=datetime(2035, 3, 26, 16, 0),
            booking_reason="unit testing",
        )
        llm_output = ExtractOutput(
            current_booking=full_state, clarification_question=None
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        confirm_result = HandlerResult(
            messages=["Please confirm"],
            choices=["Confirm", "Edit", "Cancel"],
            is_complete=False,
            updated_state=full_state.model_dump(mode="json"),
            updated_history=[],
        )
        with patch.object(
            handler, "_check_availability", new=AsyncMock(return_value=confirm_result)
        ):
            result = await handler._extract(
                "Book DEMO-C-00968 for Alpha tomorrow 2-4 PM for unit testing",
                BookingCreateState(),
                [],
                ctx,
            )

        assert result.messages[0] == "Please confirm"

    # ── TASK-011 tests ───────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_targeted_question_fallback_when_no_clarification(self, handler):
        """T11-01 / FR-5: bare-intent with no LLM clarification → targeted question for first missing slot."""
        ctx = _make_ctx()
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract(
            "I want to book a lab", BookingCreateState(), [], ctx
        )

        # BookingCreateState() has all fields None → first missing is "project"
        assert result.messages[0] == _SLOT_QUESTIONS["project"]

    @pytest.mark.asyncio
    async def test_llm_clarification_takes_precedence_over_fallback(self, handler):
        """T11-02 / FR-5 guard: LLM clarification question always wins over bare-intent fallback."""
        ctx = _make_ctx()
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(),
            clarification_question="Which lab would you like?",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract("Book a lab", BookingCreateState(), [], ctx)

        assert result.messages[0] == "Which lab would you like?"
