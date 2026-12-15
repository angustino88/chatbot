"""Tests for TASK-038: computer disambiguation rule + TIME injection override.

Covers:
  - TASK-038 AC-1: COMPUTER DISAMBIGUATION section present and correctly specified
  - TASK-038 AC-2: _TIME_RESOLUTION_RULES contains CRITICAL OVERRIDE sentence
  - TASK-038 AC-3/4/5/6: mocked _extract() behavior for computer-description path
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.capabilities.booking.agents.extract_agent import (
    SYSTEM_INSTRUCTIONS,
    _TIME_RESOLUTION_RULES,
    ExtractOutput,
)
from app.capabilities.booking.create import BookingCreateHandler
from app.capabilities.booking.state import BookingCreateState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(utc_offset: int = 420) -> MagicMock:
    ctx = MagicMock()
    ctx.emitter = MagicMock()
    ctx.emitter.emit = AsyncMock()
    ctx.utc_offset_minutes = utc_offset
    ctx.settings = MagicMock()
    ctx.settings.MAX_BOOKING_DURATION_MINUTES = 720
    ctx.settings.MIN_BOOKING_DURATION_MINUTES = 30
    ctx.lab_service = AsyncMock()
    ctx.booking_service = AsyncMock()
    return ctx


def _make_run_result(output: ExtractOutput) -> MagicMock:
    result = MagicMock()
    result.output = output
    result.new_messages.return_value = []
    return result


@pytest.fixture
def handler():
    with (
        patch("app.capabilities.booking.create.create_extract_agent") as mock_ext,
        patch("app.capabilities.booking.create.create_recommend_agent") as mock_rec,
    ):
        mock_ext.return_value = MagicMock()
        mock_rec.return_value = MagicMock()
        h = BookingCreateHandler(model=None)
        yield h


# ---------------------------------------------------------------------------
# Group A: Static prompt checks (no async, no LLM)
# ---------------------------------------------------------------------------


class TestComputerDisambiguationRule:
    """Verify COMPUTER DISAMBIGUATION section is present and correctly worded."""

    def test_computer_disambiguation_section_present(self):
        assert "COMPUTER DISAMBIGUATION" in SYSTEM_INSTRUCTIONS

    def test_computer_disambiguation_clears_lab_on_zero_match(self):
        assert "lab_id and lab_name to null" in SYSTEM_INSTRUCTIONS

    def test_computer_disambiguation_references_user_input_placeholder(self):
        assert "{computer_input}" in SYSTEM_INSTRUCTIONS

    def test_computer_disambiguation_prohibits_generic_question(self):
        assert "MUST NOT ask a generic" in SYSTEM_INSTRUCTIONS

    def test_computer_disambiguation_preserves_time_instruction(self):
        """Rule must explicitly say time extraction continues even when lab is unresolved."""
        assert "start_time and end_time" in SYSTEM_INSTRUCTIONS
        assert "injected TIME" in SYSTEM_INSTRUCTIONS

    def test_time_resolution_rules_critical_override_present(self):
        assert "CRITICAL OVERRIDE" in _TIME_RESOLUTION_RULES

    def test_time_resolution_rules_override_mentions_computer(self):
        assert "computer" in _TIME_RESOLUTION_RULES.lower()

    def test_duration_from_now_rule_present(self):
        """'for N hours from now' must map to start=TIME, end=TIME+N (not start=TIME+N)."""
        assert "for N hours from now" in _TIME_RESOLUTION_RULES
        assert "start = TIME, end = TIME" in _TIME_RESOLUTION_RULES

    def test_existing_rules_not_regressed(self):
        """Ensure existing sections are still intact."""
        assert "TIME RESOLUTION RULES" in SYSTEM_INSTRUCTIONS
        assert "DATA EXTRACTION RULES" in SYSTEM_INSTRUCTIONS
        assert "SLOT PERSISTENCE RULES" in SYSTEM_INSTRUCTIONS
        assert "LAB AND PROJECT DISAMBIGUATION" in SYSTEM_INSTRUCTIONS
        assert "SAMPLE" in SYSTEM_INSTRUCTIONS


# ---------------------------------------------------------------------------
# Group B: Mocked-handler behavior (async)
# ---------------------------------------------------------------------------


class TestComputerPathBehaviorMocked:
    """Verify _extract() handler processes computer-description path correctly."""

    @pytest.mark.asyncio
    async def test_unrecognised_computer_no_past_time_error(self, handler):
        """AC-3: When LLM returns a valid future start_time despite unresolved lab,
        _extract() MUST NOT produce 'already passed' message."""
        ctx = _make_ctx()
        now_plus_2h = datetime.now() + timedelta(hours=2)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=None,
                lab_name=None,
                project_id=1,
                project_name="ALPHA",
                start_time=now_plus_2h,
                end_time=now_plus_2h + timedelta(hours=2),
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question="I couldn't find a computer called 'personal laptop'. Please specify the lab directly.",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract(
            "lab use computer personal laptop, for project alpha, for 2 hour from now, reason testing",
            BookingCreateState(),
            [],
            ctx,
        )

        assert "already passed" not in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_unrecognised_computer_preserves_extracted_time(self, handler):
        """AC-3: start_time extracted alongside unresolved lab MUST be preserved in state."""
        ctx = _make_ctx()
        future_start = datetime.now() + timedelta(hours=2)
        future_end = future_start + timedelta(hours=2)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=None,
                start_time=future_start,
                end_time=future_end,
                phase="extracting",
            ),
            clarification_question="I couldn't find a computer called 'personal laptop'.",
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract(
            "computer personal laptop for 2 hours from now",
            BookingCreateState(),
            [],
            ctx,
        )

        assert result.updated_state["start_time"] is not None

    @pytest.mark.asyncio
    async def test_unrecognised_computer_message_references_input(self, handler):
        """AC-3: clarification question from LLM must reference the user's computer input."""
        ctx = _make_ctx()
        clarification = "I couldn't find a computer called 'personal laptop'. Please specify the lab directly."
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(lab_id=None, phase="extracting"),
            clarification_question=clarification,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract(
            "use computer personal laptop",
            BookingCreateState(),
            [],
            ctx,
        )

        assert "personal laptop" in result.messages[0].lower()

    @pytest.mark.asyncio
    async def test_valid_computer_code_resolves_lab(self, handler):
        """AC-4: A valid computer match still sets lab_id and lab_name (no regression)."""
        ctx = _make_ctx()
        future_start = datetime.now() + timedelta(hours=1)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=5,
                lab_name="DEMO-C-007C1",
                project_id=2,
                start_time=future_start,
                end_time=future_start + timedelta(hours=1),
                booking_reason="debugging",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        with patch.object(
            handler, "_check_availability", new=AsyncMock()
        ) as mock_check:
            mock_check.return_value = MagicMock(
                messages=["Booking available!"],
                updated_state=llm_output.current_booking.model_dump(mode="json"),
                updated_history=[],
                is_complete=False,
            )
            result = await handler._extract(
                "use computer DEMO-C-007C1 for 1 hour from now",
                BookingCreateState(),
                [],
                ctx,
            )

        assert mock_check.called, "Should have proceeded to availability check"

    @pytest.mark.asyncio
    async def test_lab_by_code_with_relative_time_regression(self, handler):
        """AC-5: Existing working path (lab by code + relative time) must not be broken."""
        ctx = _make_ctx()
        future_start = datetime.now() + timedelta(hours=2)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=3,
                lab_name="RLAB_05",
                project_id=1,
                project_name="BETA",
                start_time=future_start,
                end_time=future_start + timedelta(hours=2),
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        with patch.object(
            handler, "_check_availability", new=AsyncMock()
        ) as mock_check:
            mock_check.return_value = MagicMock(
                messages=["Booking available!"],
                updated_state=llm_output.current_booking.model_dump(mode="json"),
                updated_history=[],
                is_complete=False,
            )
            result = await handler._extract(
                "i want to book lab 5 for project beta reason testing for 2 hour from now",
                BookingCreateState(),
                [],
                ctx,
            )

        assert "already passed" not in " ".join(getattr(result, "messages", [])).lower()

    @pytest.mark.asyncio
    async def test_multi_turn_correction_preserves_time(self, handler):
        """AC-6: On a correction turn (non-empty history), valid future time is preserved."""
        ctx = _make_ctx()
        future_start = datetime.now() + timedelta(hours=3)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=3,
                lab_name="RLAB_05",
                project_id=1,
                project_name="BETA",
                start_time=future_start,
                end_time=future_start + timedelta(hours=1),
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )
        fake_history = [{}]  # non-empty history simulates a correction turn

        with patch.object(
            handler, "_check_availability", new=AsyncMock()
        ) as mock_check:
            mock_check.return_value = MagicMock(
                messages=["Booking available!"],
                updated_state=llm_output.current_booking.model_dump(mode="json"),
                updated_history=[],
                is_complete=False,
            )
            result = await handler._extract(
                "3 hours from now for 1 hour",
                BookingCreateState(
                    lab_id=3, lab_name="RLAB_05", project_id=1, booking_reason="testing"
                ),
                fake_history,
                ctx,
            )

        assert "already passed" not in " ".join(getattr(result, "messages", [])).lower()


# ---------------------------------------------------------------------------
# Group C: Grace-period / forward-snap validation (code-level, no LLM)
# ---------------------------------------------------------------------------


class TestGracePeriodValidation:
    """Verify that the 1-minute grace-period snap in _extract() works correctly.

    These tests mock the LLM result so only the handler's validation logic is exercised.
    All times are client-naive (utc_offset_minutes=0 for simplicity).
    """

    @pytest.mark.asyncio
    async def test_start_exactly_now_is_snapped_not_rejected(self, handler):
        """Start time == now → must be forward-snapped, NOT rejected."""
        ctx = _make_ctx(utc_offset=0)
        now = datetime.utcnow()
        duration = timedelta(hours=2)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=5,
                lab_name="RLAB_05",
                project_id=1,
                project_name="BETA",
                start_time=now,
                end_time=now + duration,
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        with patch.object(
            handler, "_check_availability", new=AsyncMock()
        ) as mock_check:
            mock_check.return_value = MagicMock(
                messages=["Available!"],
                updated_state=llm_output.current_booking.model_dump(mode="json"),
                updated_history=[],
                is_complete=False,
            )
            result = await handler._extract(
                "for 2 hours from now", BookingCreateState(), [], ctx
            )

        assert "already passed" not in " ".join(getattr(result, "messages", [])).lower()
        assert mock_check.called, (
            "Should have proceeded to availability check after snap"
        )

    @pytest.mark.asyncio
    async def test_start_30_seconds_ago_is_snapped_not_rejected(self, handler):
        """Start 30s in the past (within grace) → forward-snapped, NOT rejected."""
        ctx = _make_ctx(utc_offset=0)
        now = datetime.utcnow()
        duration = timedelta(hours=2)
        slightly_past = now - timedelta(seconds=30)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=5,
                lab_name="RLAB_05",
                project_id=1,
                project_name="BETA",
                start_time=slightly_past,
                end_time=slightly_past + duration,
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        with patch.object(
            handler, "_check_availability", new=AsyncMock()
        ) as mock_check:
            mock_check.return_value = MagicMock(
                messages=["Available!"],
                updated_state=llm_output.current_booking.model_dump(mode="json"),
                updated_history=[],
                is_complete=False,
            )
            result = await handler._extract(
                "for 2 hours from now", BookingCreateState(), [], ctx
            )

        assert "already passed" not in " ".join(getattr(result, "messages", [])).lower()

    @pytest.mark.asyncio
    async def test_start_clearly_in_past_is_rejected(self, handler):
        """Start 30 minutes in the past → must be rejected with appropriate message."""
        ctx = _make_ctx(utc_offset=0)
        now = datetime.utcnow()
        past_start = now - timedelta(minutes=30)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=5,
                lab_name="RLAB_05",
                project_id=1,
                project_name="BETA",
                start_time=past_start,
                end_time=past_start + timedelta(hours=2),
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        result = await handler._extract(
            "book 30 minutes ago", BookingCreateState(), [], ctx
        )

        assert "already passed" in " ".join(getattr(result, "messages", [])).lower()

    @pytest.mark.asyncio
    async def test_snapped_start_preserves_duration(self, handler):
        """When start is snapped forward, end must shift so duration is preserved."""
        ctx = _make_ctx(utc_offset=0)
        now = datetime.utcnow()
        duration = timedelta(hours=2)
        llm_output = ExtractOutput(
            current_booking=BookingCreateState(
                lab_id=5,
                lab_name="RLAB_05",
                project_id=1,
                project_name="BETA",
                start_time=now,
                end_time=now + duration,
                booking_reason="testing",
                phase="extracting",
            ),
            clarification_question=None,
        )
        handler._extract_agent.run = AsyncMock(
            return_value=_make_run_result(llm_output)
        )

        captured_state: BookingCreateState | None = None

        async def _capture_check(state, *args, **kwargs):
            nonlocal captured_state
            captured_state = state
            return MagicMock(
                messages=["Available!"],
                updated_state=state.model_dump(mode="json"),
                updated_history=[],
                is_complete=False,
            )

        with patch.object(handler, "_check_availability", side_effect=_capture_check):
            await handler._extract(
                "for 2 hours from now", BookingCreateState(), [], ctx
            )

        assert captured_state is not None
        snapped_duration = captured_state.end_time - captured_state.start_time
        # Duration must be preserved (within a 5-second tolerance for test execution time)
        assert abs(snapped_duration - duration) < timedelta(seconds=5)
