"""Policy Q&A agent.

Migrated from app/workflows/policy/agents/policy_agent.py.
Changes vs. original:
  - Exposed as a factory function create_policy_agent(model) so the
    PolicyQAHandler controls model injection (consistent with other agents).
  - POLICIES_DIR now points to capabilities/policy/policies/ (same relative
    path: Path(__file__).parent.parent / "policies").
  - The module-level singleton pattern is removed; the handler owns the instance.
"""

from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel

POLICIES_DIR = Path(__file__).parent.parent / "policies"


def _load_policy_content() -> str:
    """Read and concatenate all markdown policy documents."""
    policy_files = sorted(POLICIES_DIR.glob("*.md"))
    if not policy_files:
        return "(No policy documents found.)"
    return "\n\n---\n\n".join(p.read_text(encoding="utf-8") for p in policy_files)


def create_policy_agent(model: OpenAIChatModel) -> Agent[None, str]:
    """Create and return a configured policy Q&A agent.

    The agent is stateless (deps_type=None) — the message history is passed
    in by the handler on each call.  Policy documents are loaded once at
    agent creation time.
    """
    policy_content = _load_policy_content()

    system_instructions = (
        "You are a lab policy assistant. Your role is to explain lab policies "
        "and rules clearly and helpfully to users.\n\n"
        "Answer questions based solely on the policy documents provided below. "
        "Be concise and accurate. "
        "If a question is not covered by the policies, say so politely — do not make up information.\n\n"
        f"{policy_content}"
    )

    return Agent(
        model=model,
        deps_type=None,
        output_type=str,
        instructions=system_instructions,
    )
