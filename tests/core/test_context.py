"""Tests for ConversationStack.awaiting_abandon_confirm field.

Covers: TASK-014 (Foundation: ABANDON constant + ConversationStack flag)
Design: .agents/sprints/SPRINT-4/design/STORY-004-design.md
"""

from app.core.context import ConversationContext, ConversationStack


class TestConversationStackAbandonFlag:
    def test_awaiting_abandon_confirm_defaults_to_false(self):
        stack = ConversationStack()
        assert stack.awaiting_abandon_confirm is False

    def test_awaiting_abandon_confirm_can_be_set_to_true(self):
        stack = ConversationStack()
        stack.awaiting_abandon_confirm = True
        assert stack.awaiting_abandon_confirm is True

    def test_awaiting_abandon_confirm_serializes_to_json(self):
        """model_dump(mode='json') includes awaiting_abandon_confirm key."""
        stack = ConversationStack()
        data = stack.model_dump(mode="json")
        assert "awaiting_abandon_confirm" in data

    def test_awaiting_abandon_confirm_deserializes_with_default_when_key_missing(self):
        """model_validate({'active': None, 'paused': []}) → awaiting_abandon_confirm=False (backward compat)."""
        stack = ConversationStack.model_validate({"active": None, "paused": []})
        assert stack.awaiting_abandon_confirm is False

    def test_awaiting_abandon_confirm_false_in_default_dump(self):
        """model_dump(mode='json') on a default stack includes 'awaiting_abandon_confirm': False."""
        stack = ConversationStack()
        data = stack.model_dump(mode="json")
        assert data["awaiting_abandon_confirm"] is False

    def test_awaiting_abandon_confirm_preserved_through_round_trip(self):
        """Set True, dump, validate → still True."""
        stack = ConversationStack()
        stack.awaiting_abandon_confirm = True
        data = stack.model_dump(mode="json")
        restored = ConversationStack.model_validate(data)
        assert restored.awaiting_abandon_confirm is True

    def test_clear_does_not_automatically_reset_awaiting_abandon_confirm(self):
        """stack.clear() does NOT touch awaiting_abandon_confirm — orchestrator resets it explicitly."""
        stack = ConversationStack()
        ctx = ConversationContext(capability="booking.create", state={})
        stack.push(ctx)
        stack.awaiting_abandon_confirm = True
        stack.clear()
        # active and paused cleared, but flag NOT touched
        assert stack.active is None
        assert stack.paused == []
        assert stack.awaiting_abandon_confirm is True
