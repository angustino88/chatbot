"""Shared confirmation flow helpers for booking capability handlers.

All three booking sub-flows (create / update / cancel) follow the same
confirmation pattern:
  1. Parse yes/no from the user message
  2. If neither found → re-show the prompt (or, for create/update, treat the
     message as a correction — see the handlers)
  3. If yes → execute the action
  4. If no → reject

Parsing is deterministic (no LLM) and tolerant of natural replies
("ok", "yes please", "sure", "go ahead", "có", "ừ", "đồng ý" …), because a
strict parser that only accepts the literal button label makes the bot look
stupid whenever the user types instead of clicking.
"""

from __future__ import annotations

import re
import unicodedata

# Standard choice labels — handlers use these so UI buttons match the
# strings we detect with parse_confirmation().
CONFIRM_CHOICES = ["Yes", "No"]
CANCEL_CONFIRM_CHOICES = ["Yes, Cancel", "Keep it"]


def _normalize(message: str) -> str:
    low = unicodedata.normalize("NFC", message or "").strip().lower()
    low = re.sub(r"[!?.…,;:]+", " ", low)
    return re.sub(r"\s+", " ", low).strip()


# Whole-message affirmatives (after normalisation).
_YES_EXACT = {
    "y", "ya", "ye", "yes", "yep", "yeah", "yup", "yea", "ok", "okay", "oke",
    "okie", "sure", "sure thing", "of course", "correct", "right",
    "confirm", "confirmed", "go", "go ahead", "do it", "proceed", "book it",
    "looks good", "sounds good", "perfect", "great", "fine", "alright",
    "all right", "that's right", "thats right", "absolutely", "definitely",
    "please do", "approve", "agreed", "agree", "submit", "lgtm", "👍",
    # Vietnamese
    "có", "co", "ừ", "uh", "ừm", "um", "ok luôn", "đồng ý", "dong y", "được",
    "duoc", "đúng", "đúng rồi", "dung roi", "xác nhận", "xac nhan",
    "chốt", "chot", "oke luôn", "vâng", "vang", "dạ", "ờ",
}
# Whole-message negatives.
_NO_EXACT = {
    "n", "no", "nope", "nah", "not now", "no thanks", "no thank you",
    "don't", "dont", "do not", "wrong", "incorrect", "not correct",
    "wait", "hold on", "stop", "abort",
    # Vietnamese
    "không", "khong", "ko", "k0", "hông", "thôi", "thoi", "sai", "chưa",
    "chua", "không đúng", "khong dung", "đừng", "dung lai",
}

# Leading-word patterns ("yes please book it", "no, change the time").
_YES_PREFIX_RE = re.compile(
    r"^(yes|yep|yeah|yup|ok|okay|sure|confirm(ed)?|go ahead|proceed|"
    r"có|ừ|đồng ý|xác nhận|vâng|dạ|ok luôn)\b"
)
_NO_PREFIX_RE = re.compile(r"^(no|nope|nah|don't|dont|do not|không|ko|thôi|đừng)\b")

# Cancel-flow specific wording.
_CANCEL_YES_RE = re.compile(
    r"\b(cancel( it| this| that| the booking| my booking)?|yes,? cancel|"
    r"delete( it)?|remove( it)?|hủy|huỷ|huy|xóa|xoá)\b"
)
_CANCEL_NO_RE = re.compile(
    r"\b(keep( it)?|don'?t cancel|do not cancel|giữ|giu|không hủy|khong huy)\b"
)


def parse_confirmation(message: str, mode: str = "default") -> tuple[bool, bool]:
    """Return (has_yes, has_no) for a user message in a confirmation prompt.

    mode="default" — create / update confirmation ("Yes" / "No").
        "cancel" in this mode means *no* (user backs out of the action).
    mode="cancel"  — cancel-booking confirmation ("Yes, Cancel" / "Keep it").
        "cancel it" means *yes*, "keep it" means *no*.

    Both False → the message is not a yes/no answer (caller decides what to do,
    e.g. treat it as a correction). Conflicting signals → (False, False).
    """
    low = _normalize(message)
    if not low:
        return False, False

    if mode == "cancel":
        has_no = bool(_CANCEL_NO_RE.search(low)) or low in _NO_EXACT or bool(
            _NO_PREFIX_RE.match(low)
        )
        has_yes = (
            bool(_CANCEL_YES_RE.search(low))
            or low in _YES_EXACT
            or bool(_YES_PREFIX_RE.match(low))
        )
        # "don't cancel" contains "cancel" — the explicit negative wins.
        if has_no and re.search(r"(don'?t|do not|không|khong) (cancel|hủy|huy)", low):
            return False, True
    else:
        has_yes = low in _YES_EXACT or bool(_YES_PREFIX_RE.match(low))
        has_no = (
            low in _NO_EXACT
            or bool(_NO_PREFIX_RE.match(low))
            or low in ("cancel", "cancel it", "hủy", "huỷ", "huy")
        )

    if has_yes and has_no:
        return False, False
    return has_yes, has_no
