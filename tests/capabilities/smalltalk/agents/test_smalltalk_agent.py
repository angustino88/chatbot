"""Unit tests for SmallTalk agent module — TASK-012

Design: .agents/sprints/SPRINT-3/design/STORY-003-design.md
Requirements: REQ-003 FR-1, FR-2
"""

from __future__ import annotations

import pytest
from pydantic_ai.models.test import TestModel

from app.capabilities.smalltalk.agents.smalltalk_agent import (
    DEFAULT_PERSONALITY,
    SmallTalkAgentDeps,
    create_smalltalk_agent,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_model() -> TestModel:
    """Pydantic AI TestModel — works for agent construction without real API keys."""
    return TestModel()


# ---------------------------------------------------------------------------
# TestSmallTalkAgentFactory
# ---------------------------------------------------------------------------


class TestSmallTalkAgentFactory:
    """Tests for create_smalltalk_agent() factory."""

    def test_should_raise_when_personality_is_empty_string(self, mock_model):
        """FR-2: empty personality must fail fast at agent creation, not at runtime."""
        with pytest.raises(ValueError, match="personality"):
            create_smalltalk_agent(mock_model, personality="")

    def test_should_create_agent_with_default_personality(self, mock_model):
        """FR-1: factory must succeed with default personality and return an agent."""
        agent = create_smalltalk_agent(mock_model)
        assert agent is not None
        assert agent._deps_type is SmallTalkAgentDeps  # noqa: SLF001


# ---------------------------------------------------------------------------
# TestDefaultPersonality
# ---------------------------------------------------------------------------


class TestDefaultPersonality:
    """Tests that DEFAULT_PERSONALITY contains all required attributes (FR-2)."""

    def test_should_contain_personality_section_header(self):
        """FR-2: system prompt MUST have a tagged ## Personality section."""
        assert "## Personality" in DEFAULT_PERSONALITY

    def test_should_mention_tone_attribute(self):
        """FR-2: personality MUST define tone dimension."""
        assert "tone" in DEFAULT_PERSONALITY.lower()

    def test_should_mention_verbosity_attribute(self):
        """FR-2: personality MUST define verbosity dimension."""
        assert "verbosity" in DEFAULT_PERSONALITY.lower()

    def test_should_mention_domain_focus_attribute(self):
        """FR-2: personality MUST define domain_focus dimension."""
        assert "domain" in DEFAULT_PERSONALITY.lower()

    def test_should_mention_deflection_style_attribute(self):
        """FR-2: personality MUST define deflection_style dimension."""
        assert "deflection" in DEFAULT_PERSONALITY.lower()


# ---------------------------------------------------------------------------
# TestSmallTalkSystemPrompt (inspect agent instructions via internal attr)
# ---------------------------------------------------------------------------


class TestSmallTalkSystemPrompt:
    """Tests that the constructed system prompt covers required instruction types."""

    @pytest.fixture
    def system_prompt(self, mock_model) -> str:
        """Extract the static instructions string from the created agent.

        pydantic-ai stores static instructions as list[str | Callable] in _instructions.
        For a static string instructions param, _instructions[0] is the string.
        """
        agent = create_smalltalk_agent(mock_model)
        return agent._instructions[0]  # noqa: SLF001 — test-only introspection

    def test_should_include_instructions_section(self, system_prompt):
        """FR-1: system prompt must have an ## Instructions section."""
        assert "## Instructions" in system_prompt

    def test_should_instruct_casual_social_response_style(self, system_prompt):
        """FR-5: system prompt must define handling for casual/social messages."""
        lower = system_prompt.lower()
        assert "casual" in lower or "social" in lower or "greeting" in lower

    def test_should_instruct_out_of_domain_redirect(self, system_prompt):
        """FR-3: system prompt must define handling for out-of-domain messages."""
        lower = system_prompt.lower()
        assert "out-of-domain" in lower or "redirect" in lower or "unrelated" in lower

    def test_should_instruct_vague_help_prose_response(self, system_prompt):
        """FR-4: system prompt must define handling for vague help requests."""
        lower = system_prompt.lower()
        assert "help" in lower and (
            "prose" in lower or "list" in lower or "bullet" in lower
        )

    def test_should_warn_against_bullet_lists(self, system_prompt):
        """FR-4: system prompt must explicitly forbid bullet/numbered lists."""
        lower = system_prompt.lower()
        assert "bullet" in lower or "numbered list" in lower or "no list" in lower

    def test_should_warn_lab_adjacent_is_not_out_of_domain(self, system_prompt):
        """FR-3/EC-5: system prompt must clarify lab-adjacent messages are NOT out-of-domain."""
        lower = system_prompt.lower()
        assert (
            "lab-adjacent" in lower
            or "not out-of-domain" in lower
            or "lab booking" in lower
        )
