"""LabStatusHandler — stateless lab availability/status capability.

Answers five query types without an LLM:
  - Summary: "any labs free?" → counts from /labs/lab-dashboard/summary
    - Specific (computer_name): "is DEMO-C-00969 free?" → live status
  - Specific (RLAB code): "is RLAB_20 free?" → lookup by lab_name field
  - Free listing: "which labs are free?" → up to 5 computer_names + offer to book
  - Filtered count: "how many labs are offline?" → single-status count
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel
from rapidfuzz import fuzz, process

from app.capabilities.base import HandlerContext, HandlerResult


# ---------------------------------------------------------------------------
# State model
# ---------------------------------------------------------------------------


class LabStatusState(BaseModel):
    """Minimal state for a stateless one-shot handler."""

    phase: Literal["done"] = "done"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STATUS_DISPLAY: dict[str, str] = {
    "free": "free",
    "active": "active (in use)",
    "offline": "offline",
    "maintaining": "under maintenance",
    "inactive": "inactive",
}

# TASK-036: score threshold for fuzzy lab name matching
_FUZZY_SCORE_CUTOFF = 60

# Regex for computer_name tokens (e.g. DEMO-C-00969)
_LAB_NAME_PATTERN = re.compile(r"\b([A-Za-z]{2,5}-[A-Za-z]-\d{3,6}[A-Za-z0-9]*)\b")

# TASK-037: regex for internal RLAB codes (e.g. RLAB_20)
_RLAB_PATTERN = re.compile(r"\b(RLAB_\d+)\b", re.IGNORECASE)

# TASK-034: phrases that trigger the free-listing path (checked before summary)
_FREE_LISTING_KEYWORDS: list[str] = [
    "which labs are free",
    "which labs are available",
    "what labs are free",
    "what labs are available",
    "show me free labs",
    "list free labs",
    "can i book a lab",
    "any labs i can use",
    "which lab can i use",
    "what lab can i use",
]

# TASK-035: summary keywords (unchanged from TASK-032)
_SUMMARY_KEYWORDS: list[str] = [
    "any labs free",
    "labs free",
    "labs available",
    "how many labs",
    "lab status",
    "available labs",
    "free labs",
    "labs right now",
    "any free",
    "all labs",
    "overview",
]

# TASK-035: status keyword → canonical status key (for filtered count queries)
# Ordered by length descending in iteration to prefer longest match
_FILTERED_STATUS_KEYWORDS: dict[str, str] = {
    "under maintenance": "maintaining",
    "being used": "active",
    "in use": "active",
    "maintenance": "maintaining",
    "maintaining": "maintaining",
    "unavailable": "inactive",
    "inactive": "inactive",
    "offline": "offline",
    "available": "free",
    "active": "active",
    "busy": "active",
    "open": "free",
    "free": "free",
}

# TASK-035: count-query trigger phrases
_COUNT_PHRASES: list[str] = [
    "how many",
    "how much",
    "are there any labs",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_rlab_code(message: str) -> str | None:
    """Return UPPER-cased RLAB code (e.g. 'RLAB_20') if found."""
    m = _RLAB_PATTERN.search(message)
    return m.group(1).upper() if m else None


def _extract_lab_name(message: str) -> str | None:
    """Return UPPER-cased lab computer name (e.g. 'DEMO-C-00969') if found."""
    m = _LAB_NAME_PATTERN.search(message)
    return m.group(1).upper() if m else None


def _detect_filtered_count(msg_lower: str) -> str | None:
    """Return status_key if a single-status count phrase is detected, else None."""
    if not any(p in msg_lower for p in _COUNT_PHRASES):
        return None
    # Longest keyword match first to avoid substring collisions
    for kw in sorted(_FILTERED_STATUS_KEYWORDS, key=len, reverse=True):
        if kw in msg_lower:
            return _FILTERED_STATUS_KEYWORDS[kw]
    return None


def _classify_query(message: str) -> tuple[str, str | None]:
    """Classify a user message into a query type.

    Priority order:
      1. RLAB code pattern → ("specific_rlab", rlab_code)
      2. computer_name pattern → ("specific", computer_name)
      3. Filtered count phrase → ("filtered_count", status_key)
      4. Free listing keyword → ("free_listing", None)
      5. Summary keyword or default → ("summary", None)
    """
    msg_lower = message.lower()

    # 1. RLAB code (highest priority)
    rlab_code = _extract_rlab_code(msg_lower)
    if rlab_code:
        return ("specific_rlab", rlab_code)

    # 2. Computer name pattern
    computer_name = _extract_lab_name(msg_lower)
    if computer_name:
        return ("specific", computer_name)

    # 3. Filtered count (single-status count query)
    status_key = _detect_filtered_count(msg_lower)
    if status_key:
        return ("filtered_count", status_key)

    # 4. Free listing intent
    for kw in _FREE_LISTING_KEYWORDS:
        if kw in msg_lower:
            return ("free_listing", None)

    # 5. Summary (default)
    return ("summary", None)


def _format_summary(summary: dict) -> str:
    """Format the /labs/lab-dashboard/summary API response into a human message."""
    total = summary.get("total", "?")
    status = summary.get("status", {})
    free = status.get("free", 0)
    active = status.get("active", 0)
    offline = status.get("offline", 0)
    maintaining = status.get("maintaining", 0)
    inactive = status.get("inactive", 0)
    return (
        "Here's the current lab status overview:\n"
        f"• Free: {free}\n"
        f"• Active (in use): {active}\n"
        f"• Offline: {offline}\n"
        f"• Maintaining: {maintaining}\n"
        f"• Inactive: {inactive}\n"
        f"Total labs: {total}"
    )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


class LabStatusHandler:
    """Stateless handler for lab availability queries."""

    capability = "lab_status.query"

    def initial_state(self) -> dict[str, Any]:
        """Return the initial (and only) state for this stateless handler."""
        return LabStatusState().model_dump(mode="json")

    def welcome_messages(self) -> list[str] | None:
        """No welcome message — this is a stateless one-shot capability."""
        return None

    async def handle(
        self,
        message: str,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        ctx: HandlerContext,
    ) -> HandlerResult:
        """Route query to the appropriate sub-handler."""
        query_type, token = _classify_query(message)
        if query_type == "specific_rlab":
            return await self._handle_rlab_lab(token, ctx)
        if query_type == "specific":
            return await self._handle_specific_lab(token, ctx)
        if query_type == "filtered_count":
            return await self._handle_filtered_count(token, ctx)
        if query_type == "free_listing":
            return await self._handle_free_listing(ctx)
        return await self._handle_summary(ctx)

    async def _handle_summary(self, ctx: HandlerContext) -> HandlerResult:
        """Fetch /labs/lab-dashboard/summary and return formatted counts."""
        try:
            summary = await ctx.lab_service.get_lab_dashboard_summary()
        except Exception:
            return self._api_error_result()
        return HandlerResult(
            messages=[_format_summary(summary)],
            is_complete=True,
            updated_state=LabStatusState().model_dump(mode="json"),
            updated_history=[],
        )

    async def _handle_specific_lab(
        self, computer_name: str | None, ctx: HandlerContext
    ) -> HandlerResult:
        """Fetch full lab list and filter client-side by computer_name.

        Falls back to fuzzy matching when exact match fails (TASK-036).
        """
        try:
            all_labs = await ctx.lab_service.get_lab_dashboard_list()
        except Exception:
            return self._api_error_result()

        matched = next(
            (
                lab
                for lab in all_labs
                if isinstance(lab, dict)
                and isinstance(lab.get("computer"), dict)
                and lab["computer"].get("computer_name", "").upper()
                == (computer_name or "").upper()
            ),
            None,
        )

        if matched is not None:
            status_raw = matched["computer"].get("status", "unknown")
            status_label = _STATUS_DISPLAY.get(status_raw, status_raw)
            return HandlerResult(
                messages=[f"Lab {computer_name} is currently {status_label}."],
                is_complete=True,
                updated_state=LabStatusState().model_dump(mode="json"),
                updated_history=[],
            )

        # TASK-036: fuzzy fallback against all computer_names
        all_names = [
            lab["computer"]["computer_name"]
            for lab in all_labs
            if isinstance(lab.get("computer"), dict)
            and lab["computer"].get("computer_name")
        ]
        matches = process.extract(
            computer_name or "",
            all_names,
            scorer=fuzz.WRatio,
            score_cutoff=_FUZZY_SCORE_CUTOFF,
            limit=3,
        )
        if matches:
            suggestions = ", ".join(m[0] for m in matches)
            msg = (
                f"I couldn't find a lab called '{computer_name}'. "
                f"Did you mean one of these? {suggestions}"
            )
        else:
            msg = (
                f"I couldn't find any lab matching '{computer_name}'. "
                "You can ask me 'what labs are free?' to see available labs."
            )
        return HandlerResult(
            messages=[msg],
            is_complete=True,
            updated_state=LabStatusState().model_dump(mode="json"),
            updated_history=[],
        )

    async def _handle_rlab_lab(
        self, rlab_code: str, ctx: HandlerContext
    ) -> HandlerResult:
        """Lookup lab by RLAB internal code (lab_name field in API response)."""
        try:
            all_labs = await ctx.lab_service.get_lab_dashboard_list()
        except Exception:
            return self._api_error_result()

        matched = next(
            (
                lab
                for lab in all_labs
                if isinstance(lab, dict)
                and lab.get("lab_name", "").upper() == rlab_code.upper()
            ),
            None,
        )

        if matched is not None:
            computer = matched.get("computer") or {}
            cname = computer.get("computer_name", "unknown")
            status_raw = computer.get("status", "unknown")
            status_label = _STATUS_DISPLAY.get(status_raw, status_raw)
            return HandlerResult(
                messages=[f"Lab {rlab_code} ({cname}) is currently {status_label}."],
                is_complete=True,
                updated_state=LabStatusState().model_dump(mode="json"),
                updated_history=[],
            )

        # Fuzzy fallback against all RLAB codes
        all_rlab_codes = [
            lab.get("lab_name", "") for lab in all_labs if lab.get("lab_name")
        ]
        matches = process.extract(
            rlab_code,
            all_rlab_codes,
            scorer=fuzz.WRatio,
            score_cutoff=_FUZZY_SCORE_CUTOFF,
            limit=3,
        )
        if matches:
            suggestions = ", ".join(m[0] for m in matches)
            msg = f"I couldn't find lab {rlab_code}. Did you mean: {suggestions}?"
        else:
            msg = (
                f"I couldn't find any lab with code {rlab_code}. "
                "You can ask me 'what labs are free?' to see available labs."
            )
        return HandlerResult(
            messages=[msg],
            is_complete=True,
            updated_state=LabStatusState().model_dump(mode="json"),
            updated_history=[],
        )

    async def _handle_free_listing(self, ctx: HandlerContext) -> HandlerResult:
        """Return up to 5 free lab computer_names + offer to book (TASK-034)."""
        try:
            free_labs = await ctx.lab_service.get_lab_dashboard_list(status="free")
        except Exception:
            return self._api_error_result()

        count = len(free_labs)
        if count == 0:
            try:
                summary = await ctx.lab_service.get_lab_dashboard_summary()
                suffix = "\n\n" + _format_summary(summary)
            except Exception:
                suffix = ""
            return HandlerResult(
                messages=["No labs are free right now." + suffix],
                is_complete=True,
                updated_state=LabStatusState().model_dump(mode="json"),
                updated_history=[],
            )

        names = [
            lab["computer"]["computer_name"]
            for lab in free_labs
            if isinstance(lab.get("computer"), dict)
            and lab["computer"].get("computer_name")
        ]
        display = names[:5]
        text = f"There are {count} free lab(s) available: {', '.join(display)}"
        if count > 5:
            text += f" \u2026and {count - 5} more"
        text += ".\n\nWould you like to book one?"
        return HandlerResult(
            messages=[text],
            is_complete=True,
            updated_state=LabStatusState().model_dump(mode="json"),
            updated_history=[],
        )

    async def _handle_filtered_count(
        self, status_key: str | None, ctx: HandlerContext
    ) -> HandlerResult:
        """Return a single-status count from the summary endpoint (TASK-035)."""
        try:
            summary = await ctx.lab_service.get_lab_dashboard_summary()
        except Exception:
            return self._api_error_result()

        count = summary.get("status", {}).get(status_key or "", 0)
        label = _STATUS_DISPLAY.get(status_key or "", status_key or "unknown")
        if count == 0:
            text = f"No labs are currently {label}."
        else:
            text = f"There are {count} {label} lab(s) right now."
        return HandlerResult(
            messages=[text],
            is_complete=True,
            updated_state=LabStatusState().model_dump(mode="json"),
            updated_history=[],
        )

    def _api_error_result(self) -> HandlerResult:
        return HandlerResult(
            messages=["I couldn't check lab availability right now. Please try again."],
            is_complete=True,
            updated_state=LabStatusState().model_dump(mode="json"),
            updated_history=[],
        )
