"""Intent routing constants and result model.

Capability identifiers are dotted strings that match the `capability`
attribute on each CapabilityHandler class.  Using module-level constants
avoids magic-string scatter across the codebase.
"""

from __future__ import annotations

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Capability identifiers — single source of truth
# ---------------------------------------------------------------------------

BOOKING_CREATE = "booking.create"
BOOKING_UPDATE = "booking.update"
BOOKING_CANCEL = "booking.cancel"
BOOKING_LIST = "booking.list"
POLICY_QA = "policy.qa"
SMALLTALK = "smalltalk"
LAB_STATUS = "lab_status.query"

# Routing signal returned by the context-aware IntentAgent when the user's
# message is a direct response to the active handler's pending question.
# This is NOT a dispatchable capability — no handler is registered for it.
CONTINUATION = "continuation"

# Routing signal returned by the context-aware IntentAgent when the user wants
# to abandon the current workflow entirely (e.g., "never mind", "forget it").
# This is NOT a dispatchable capability — no handler is registered for it.
# Must NOT appear in STATELESS_CAPABILITIES or BUTTON_INTENTS.
ABANDON = "abandon"

# All valid capability identifiers (including routing signals)
ALL_CAPABILITIES: frozenset[str] = frozenset(
    {
        BOOKING_CREATE,
        BOOKING_UPDATE,
        BOOKING_CANCEL,
        BOOKING_LIST,
        POLICY_QA,
        SMALLTALK,
        LAB_STATUS,
        CONTINUATION,
        ABANDON,
    }
)

# Stateless capabilities are handled inline — no ConversationStack push/pop.
# Their handler is called once per message and the result is returned immediately.
STATELESS_CAPABILITIES: frozenset[str] = frozenset({POLICY_QA, SMALLTALK, LAB_STATUS})

# Button labels emitted by SmallTalkHandler mapped to their capability.
# Used by the Orchestrator as a rule-based fast path before calling the LLM.
BUTTON_INTENTS: dict[str, str] = {
    "Book a lab": BOOKING_CREATE,
    "Update a booking": BOOKING_UPDATE,
    "Cancel a booking": BOOKING_CANCEL,
    "Lab policies": POLICY_QA,
}


# ---------------------------------------------------------------------------
# IntentResult — structured output of the intent classifier agent
# ---------------------------------------------------------------------------


class IntentResult(BaseModel):
    """Structured output of the intent classifier agent.

    Kept intentionally minimal: capability is all the Orchestrator needs.
    Confidence scoring and extracted_slots were evaluated and rejected —
    this single-domain bot does not benefit from that complexity.
    """

    capability: str
