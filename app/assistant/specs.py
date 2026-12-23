"""Equipment by specification: from the user's words to the backend's match request, and back to plain rows.

The backend does the matching (``POST /labs/equipment/actions/match``): it converts units, checks loans,
reservations and downtime, and ranks. This module only finds the ids that a name such as "bandwidth" stands for,
and never guesses between two.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field
from pydantic_ai import ModelRetry

from app.labmango.models import EquipmentMatch, NamedRef, SpecDefinition

from .text import closest, squash, words

MAX_SPECS_LISTED = 40
_OPS = {
    "at_least": "gte",
    "at_most": "lte",
    "between": "between",
    "equals": "eq",
    "not_equals": "neq",
    "one_of": "in",
    "contains": "contains",
}
# "1GHz" in one string: models write the unit into the value now and then.
_NUMBER_WITH_UNIT = re.compile(r"^([-+]?\d+(?:\.\d+)?)\s*([^\d\s.,][^\s]*)$")
_HAS_SEPARATOR = re.compile(r"^[-+]?\d[\d.]*,[\d.,]*")


class SpecNeed(BaseModel):
    """One specification the equipment must have."""

    spec: str = Field(description='Specification name, e.g. "bandwidth" or "channels"')
    condition: Literal[
        "at_least", "at_most", "between", "equals", "not_equals", "one_of", "contains"
    ] = Field(
        description="contains is for text; at_least, at_most and between for numbers"
    )
    values: list[Annotated[str, BeforeValidator(str)]] = Field(
        min_length=1,
        max_length=20,
        description="One value; two for between (lowest, highest); several for one_of. Plain numbers such as "
        "1000 or 1.5; yes or no for a yes/no specification",
    )
    unit: str | None = Field(
        default=None, description='Unit of the numbers as the user gave it, e.g. "GHz"'
    )
    nice_to_have: bool = Field(
        default=False, description="True when the user would like it but can do without"
    )


def pick(name: str, options: Iterable[Any]) -> list[Any]:
    """The options ``name`` can mean: the one with this very name, else all that contain its words."""
    options = list(options)
    wanted = squash(name)
    if not wanted:
        return []
    if exact := [o for o in options if squash(o.name) == wanted]:
        return exact
    asked = words(name)
    return [
        o
        for o in options
        if wanted in squash(o.name) or all(w in squash(o.name) for w in asked)
    ]


def _describe(definition: SpecDefinition) -> str:
    extra = definition.unit or {"boolean": "yes/no"}.get(definition.value_type.value)
    return f"{definition.name} ({extra})" if extra else definition.name


def _choices(name: str, definitions: list[SpecDefinition]) -> list[str]:
    """Specifications to choose from, the most similar first."""
    similar = closest(name, [d.name for d in definitions])
    ordered = sorted(
        definitions,
        key=lambda d: similar.index(d.name) if d.name in similar else len(similar),
    )
    return [_describe(d) for d in ordered[:MAX_SPECS_LISTED]]


def _values(need: SpecNeed, definition: SpecDefinition) -> tuple[list[str], str]:
    unit = (need.unit or "").strip()
    values = [v.strip() for v in need.values]
    if definition.value_type.value != "number":
        return values, ""
    numbers = []
    for value in values:
        if _HAS_SEPARATOR.match(value):
            # The backend reads a comma as the decimal point: "1,000" would become 1.
            raise ModelRetry(
                f"Write {value!r} as a plain number: no thousands separator, a point for decimals."
            )
        if match := _NUMBER_WITH_UNIT.match(value):
            value, found = match.groups()
            if unit and found != unit:
                raise ModelRetry(f"Give all values of {need.spec!r} in one unit.")
            unit = found
        numbers.append(value)
    return numbers, unit


def to_requirements(
    needs: list[SpecNeed], definitions: list[SpecDefinition]
) -> list[dict[str, Any]] | dict[str, Any]:
    """The request's requirements, or an error result when a name is unknown or means several things."""
    requirements = []
    for need in needs:
        found = pick(need.spec, definitions)
        if len(found) != 1:
            problem = (
                "Several specifications match"
                if found
                else "No specification is called"
            )
            return {
                "error": f"{problem} {need.spec!r}. Use one of these if it is clearly what the user means; "
                "otherwise ask the user.",
                "specifications": _choices(need.spec, found or definitions),
            }
        definition = found[0]
        values, unit = _values(need, definition)
        if need.condition == "between" and len(values) != 2:
            raise ModelRetry("between needs two values: the lowest and the highest.")
        if need.condition not in {"between", "one_of"} and len(values) != 1:
            raise ModelRetry(
                f"{need.condition} takes one value; use one_of for several."
            )
        requirement: dict[str, Any] = {
            "spec_definition_id": definition.id,
            "op": _OPS[need.condition],
            "value": values if need.condition in {"between", "one_of"} else values[0],
            "required": not need.nice_to_have,
        }
        if unit:
            requirement["unit"] = unit
        requirements.append(requirement)
    return requirements


def pick_kinds(
    name: str, kinds: list[NamedRef], categories: list[NamedRef]
) -> tuple[str, list[NamedRef]]:
    """What "oscilloscope" stands for: ``("kind_id", …)`` or ``("category_id", …)``; no rows when nothing fits."""
    found_kinds, found_categories = pick(name, kinds), pick(name, categories)
    if len(found_kinds) == 1:
        return "kind_id", found_kinds
    if len(found_categories) == 1:  # one category instead of its many kinds
        return "category_id", found_categories
    return "kind_id", found_kinds


def match_view(match: EquipmentMatch) -> dict[str, Any]:
    view: dict[str, Any] = {
        "equipment_id": match.equipment.id,
        "name": match.equipment.name,
        "product_model": match.product_model.name if match.product_model else None,
        "specs": {r.name: r.actual or "not recorded" for r in match.requirements},
        "location": match.location or None,
    }
    if not_met := [r.name for r in match.requirements if r.status.value != "matched"]:
        view["not_met"] = not_met
    if match.condition and match.condition.value != "operational":
        view["condition"] = match.condition.label
    if match.is_on_loan:
        view["on_loan_now"] = True
    return view
