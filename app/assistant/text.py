"""Small text-matching helpers: accent folding, BM25 ranking and "did you mean" for names.

Plain Python on purpose. The collections are small (guideline sections, bench names), so an index service or
an embedding model would add a dependency and a network call without finding more.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher

_WORD = re.compile(r"[^\W_]+")
_DIGITS = re.compile(r"\d+")
# Below this similarity a name is a different name, not a typo.
CLOSE_ENOUGH = 0.72


def fold(text: str) -> str:
    """Lower case without accents, so "Đặt lịch" and "dat lich" compare equal."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return plain.replace("đ", "d")


def words(text: str) -> list[str]:
    """Folded words, with a plural "s" removed so "bookings" finds "booking"."""
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in _WORD.findall(fold(text))
    ]


def bm25(query: str, documents: Sequence[str]) -> list[float]:
    """The BM25 relevance of each document to ``query``; 0 when they share no word."""
    docs = [Counter(words(d)) for d in documents]
    if not docs:
        return []
    lengths = [sum(d.values()) for d in docs]
    average = (sum(lengths) / len(docs)) or 1.0
    scores = [0.0] * len(docs)
    for term in set(words(query)):
        containing = sum(1 for d in docs if term in d)
        if not containing:
            continue
        idf = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for i, doc in enumerate(docs):
            if tf := doc[term]:
                norm = 1.2 * (0.25 + 0.75 * lengths[i] / average)
                scores[i] += idf * tf * 2.2 / (tf + norm)
    return scores


def squash(text: str) -> str:
    """Folded letters and digits only: "RF-Bench 7" and "rfbench7" are the same name."""
    return "".join(_WORD.findall(fold(text)))


def similarity(query: str, name: str) -> float:
    """0 to 1. Names whose numbers differ are never close: bench 7 is not a typo of bench 17."""
    a, b = squash(query), squash(name)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    wanted = {int(d) for d in _DIGITS.findall(query)}
    if wanted and not wanted <= {int(d) for d in _DIGITS.findall(name)}:
        return 0.0
    if a in b:
        return 0.9
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def closest(query: str, names: Iterable[str], limit: int = 5) -> list[str]:
    """The names most like ``query``, best first."""
    scored = sorted(
        ((similarity(query, n), n) for n in dict.fromkeys(names)),
        key=lambda pair: (-pair[0], pair[1]),
    )
    return [name for score, name in scored if score >= CLOSE_ENOUGH][:limit]
