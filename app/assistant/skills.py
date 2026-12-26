"""Which tools the model sees for a turn: what the user may do, then what the conversation is about.

A model picks better from ten tools than from twenty, and every definition is paid for on every call. Tools are
grouped into skills:

1. **Permission.** A skill the user's role can never use is not offered. The backend still checks every call;
   this only saves the model from trying. Unknown permissions hide nothing.
2. **Topic.** Words in the message (English and Vietnamese) turn skills on. The set only grows during a
   conversation, because a changed tool list restarts the provider's prompt cache.
3. **When in doubt, offer more.** Until a message has said what it is about, every permitted tool is offered; and
   a narrowed model can call ``load_more_tools``, which runs the turn again with all of them.
"""

from __future__ import annotations

import re

from .text import fold

STATUS = "status"
EQUIPMENT = "equipment"
LOAD_MORE = "load_more_tools"

# Tools not listed here (bookings, rules, lab documents, projects, a named bench's status, buttons) are always offered.
SKILL_TOOLS: dict[str, frozenset[str]] = {
    STATUS: frozenset(
        {"resource_details", "find_resources_by_status", "list_rooms", "lab_overview"}
    ),
    # Inventory and bench setup together: "which scopes can go on bench 2?" is both.
    EQUIPMENT: frozenset(
        {
            "find_equipment",
            "count_equipment",
            "find_equipment_by_specs",
            "equipment_for_bench_setup",
            "list_setup_templates",
            "check_setup_template",
        }
    ),
}
ALL_SKILLS = frozenset(SKILL_TOOLS)

# LabMango permission a skill needs (core/users/permissions.py in lab-mango).
LAB_OPERATIONS = "lab_operations.manage"
SKILL_PERMISSION = {EQUIPMENT: LAB_OPERATIONS}

# Matched against folded text (lower case, no accents), at the start of a word.
_BOOKING = (
    r"book|reserv|cancel|resched|extend|postpone|shorten|slot|availab|free\b|project|rule|polic|guideline"
    r"|approv|bk-?\d"
    r"|safety|procedure|sops?\b|handbook|regulation|allowed|permitted|visitor"
    r"|dat (ban|lich|cho|truoc|phong)|huy\b|lich\b|gia han|doi (gio|lich|ngay)|con trong|quy dinh|noi quy|du an"
    r"|chinh sach|an toan|quy trinh|duoc phep"
)
_TOPICS = {
    STATUS: (
        r"status|offline|online|working|maint|broken|out of (service|order)|busy|occup|in use|utili[sz]"
        r"|overview|summary|right now|currently|at the moment|upcoming|list (all )?(the )?bench|computer|pcs?\b"
        r"|rooms?\b|favou?rite|licen[sc]e|sample|document|down\b|(is|are|what'?s) on\b"
        r"|trang thai|tinh trang|bao tri|bi hong|may tinh|phong\b|dang (dung|su dung|ban)|yeu thich|tong quan"
        r"|hien tai|bay gio|luc nay|sap toi"
    ),
    EQUIPMENT: (
        r"equipment|instrument|device|gear\b|assets?\b|inventor|units?\b|serial|sn\b|sku\b|calibrat"
        r"|loan|lent|borrow|overdue|(oscillo)?scopes?\b|analy[sz]er|generator|(multi)?meters?\b|probe|power suppl|manufactur|product model"
        r"|warrant|firmware|owner|how many|count|where (is|are)|where'?s|location of"
        r"|thiet bi|dung cu|may (do|phat|hien song|phan tich)|hieu chuan|so (seri|may)|cho muon|muon\b|qua han"
        r"|bao nhieu|o dau|nguon dien"
        r"|set ?-?up|setting up|template|put on|equip\b|assembl|install|missing|kit\b|need for"
        r"|specs?\b|specification|bandwidth|channels?\b|\d+ ?[kmgt]?hz\b|bang thong|thong so|tan so|kenh\b"
        r"|lap dat|thiet lap|bo tri|cau hinh|(ban )?mau\b|con thieu"
    ),
}
_BOOKING_RE = re.compile(rf"\b(?:{_BOOKING})")
_TOPIC_RE = {skill: re.compile(rf"\b(?:{words})") for skill, words in _TOPICS.items()}
# A model or serial number: letters and at least three digits in one word, but not a time like 14h30.
_PART_NUMBER = re.compile(
    r"\b(?!\d+h\d*\b)(?=[a-z0-9]*[a-z])(?:[a-z]*\d){3,}[a-z0-9]*\b"
)


def allowed_skills(permissions: frozenset[str] | None) -> frozenset[str]:
    """Skills this user's permissions can use. ``None`` (not reported by the backend) allows all."""
    if permissions is None:
        return ALL_SKILLS
    return frozenset(
        skill
        for skill in ALL_SKILLS
        if SKILL_PERMISSION.get(skill) is None or SKILL_PERMISSION[skill] in permissions
    )


def topics(text: str) -> frozenset[str] | None:
    """The skills ``text`` asks for: empty for a plain booking question, None when it does not say."""
    folded = fold(text)
    found = {skill for skill, regex in _TOPIC_RE.items() if regex.search(folded)}
    if _PART_NUMBER.search(folded):
        found.add(EQUIPMENT)
    if found or _BOOKING_RE.search(folded):
        return frozenset(found)
    return None


def next_skills(active: frozenset[str] | None, text: str) -> frozenset[str] | None:
    """The conversation's skills after a new message. None: not known yet, so offer everything."""
    found = topics(text)
    if found is None:
        return active
    return found | (active or frozenset())


def is_offered(tool: str, skills: frozenset[str], allowed: frozenset[str]) -> bool:
    if tool == LOAD_MORE:
        return bool(allowed - skills)
    return not any(
        tool in tools for skill, tools in SKILL_TOOLS.items() if skill not in skills
    )
