"""Checks that the agent's final answer is grounded in what the tools actually returned.

Two checks, both deterministic and model-independent:

1. Citations: every [S#] marker must refer to a passage retrieved in this session.
2. Figures: every money amount, percentage or age-like number in the answer must
   appear in the retrieved passages, the eligibility results, the user's profile or
   the user's own words. This catches the most harmful hallucination in this
   domain: a wrong benefit amount or income limit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CITE = re.compile(r"\[(S\d{1,3})\]")
_NUM = re.compile(
    r"(?:₹|rs\.?|inr)?\s*(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)\s*(lakh|lakhs|lac|crore|crores|k)?",
    re.IGNORECASE,
)
_SCALE = {"lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "crore": 10_000_000, "crores": 10_000_000, "k": 1_000}
MIN_CHECKED = 11  # small counts ("3 instalments", "2 schemes") are not checked


@dataclass
class GroundingReport:
    unknown_citations: list[str] = field(default_factory=list)
    unsupported_figures: list[str] = field(default_factory=list)
    has_figures_without_citation: bool = False

    @property
    def ok(self) -> bool:
        return not (self.unknown_citations or self.unsupported_figures or self.has_figures_without_citation)

    def feedback(self) -> str:
        parts = []
        if self.unknown_citations:
            parts.append(f"These citations do not match any retrieved passage: {', '.join(self.unknown_citations)}.")
        if self.unsupported_figures:
            parts.append(
                "These figures are not in the retrieved passages or eligibility results: "
                f"{', '.join(self.unsupported_figures)}. Remove them, or search for the passage that states them."
            )
        if self.has_figures_without_citation:
            parts.append("Add [S#] citations for the amounts and limits you state.")
        return " ".join(parts)


def numbers_in(text: str) -> set[float]:
    values: set[float] = set()
    for m in _NUM.finditer(text or ""):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        values.add(v)
        if unit:
            values.add(v * _SCALE[unit])
    return values


def check_answer(answer: str, evidence_texts: list[str], known_citations: set[str]) -> GroundingReport:
    report = GroundingReport()
    cited = set(_CITE.findall(answer))
    report.unknown_citations = sorted(c for c in cited if c not in known_citations)

    evidence: set[float] = set()
    for t in evidence_texts:
        evidence |= numbers_in(t)

    body = _CITE.sub(" ", answer)
    unsupported, material = [], False
    for m in _NUM.finditer(body):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        scaled = v * _SCALE[unit] if unit else v
        if scaled < MIN_CHECKED and not unit and "₹" not in m.group(0):
            continue
        material = True
        if v not in evidence and scaled not in evidence:
            unsupported.append(m.group(0).strip())
    report.unsupported_figures = sorted(set(unsupported))
    report.has_figures_without_citation = material and not cited and bool(known_citations)
    return report
