"""Household benefit planner: deterministic, explainable, no LLM involved.

Given a household (shared facts + members), it:

1. Evaluates every scheme available in the state for every member.
2. Selects beneficiaries: per-person schemes go to every eligible member;
   household-scope schemes ("one per family") go to one member, chosen by a
   stated rule (family head first, then a confirmed over a likely result, then the eldest).
3. Resolves conflicts (e.g. CSSS can't be combined with another scholarship).
4. Totals the value: recurring cash a year, one-time grants, insurance/health
   cover and access to credit, kept separate because they are not comparable.
5. Finds near-misses: actions the family can take ("open a bank account") or
   milestones they will reach ("turns 60 in 2 years", "after joining college")
   that unlock more schemes.
6. Ranks the open questions by how many undecided schemes each answer would settle.
7. Builds an ordered application roadmap (see roadmap.py).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any

from .corpus import SchemeDoc, SchemeMeta
from .profile import FIELD_QUESTIONS, HOUSEHOLD_FIELDS, Household, Profile
from .rules import EligibilityResult, RuleBook, Tri, evaluate, question_for

GOOD = ("eligible", "likely_eligible")

# Personal questions only worth asking within a plausible age range. A rule may still mark the fact
# "unknown" (e.g. an 81-year-old's studies), but asking it wastes the family's time.
QUESTION_AGE_RANGE: dict[str, tuple[int, int]] = {
    "education_level": (14, 35),
    "studied_govt_school_6_to_12": (16, 35),
    "class12_top_80_percentile": (16, 35),
    "occupation": (15, 120),
    "wants_business_loan": (18, 64),
    "business_stage": (18, 64),
    "availed_govt_business_loan_5y": (18, 64),
    "artisan_trade": (18, 75),
    "is_pregnant_or_lactating": (15, 50),
    "govt_employee_self": (18, 65),
    "has_bank_account": (10, 120),
    "is_family_head": (18, 120),
}


def worth_asking(field_name: str, facts: dict[str, Any]) -> bool:
    age = facts.get("age")
    if field_name == "is_pregnant_or_lactating" and facts.get("gender") in ("male",):
        return False
    rng = QUESTION_AGE_RANGE.get(field_name)
    return age is None or rng is None or rng[0] <= age <= rng[1]


@lru_cache(maxsize=1)
def load_actions() -> dict:
    return json.loads(resources.files("yojana_mitra.data").joinpath("actions.json").read_text("utf-8"))


@dataclass
class PlanItem:
    scheme_id: str
    scheme_name: str
    member_key: str | None
    beneficiary: str
    status: str
    scope: str
    kind: str | None
    annual_inr: int | None
    amount_inr: int | None
    note: str | None
    enrolment_open: bool
    enrolment_note: str | None
    apply_via: str | None
    documents: tuple[str, ...]
    deadline: str | None
    conflict_note: str | None = None


@dataclass
class Unlock:
    kind: str  # action | milestone | age
    key: str
    member_key: str
    member_name: str
    text: str
    scheme_ids: list[str] = field(default_factory=list)
    scheme_names: list[str] = field(default_factory=list)


@dataclass
class Plan:
    members: list[str]
    items: list[PlanItem]
    closed: list[PlanItem]
    conflicts: list[str]
    unlocks: list[Unlock]
    questions: list[str]
    totals: dict[str, Any]
    roadmap: list[Any]
    results: dict[str, dict[str, EligibilityResult]]  # member_key -> scheme_id -> result
    question_fields: list[str] = field(default_factory=list)  # the profile field each question asks about

    def to_dict(self) -> dict[str, Any]:
        return {
            "members": self.members,
            "benefits": [
                {k: v for k, v in asdict(i).items() if k not in ("documents", "member_key", "scope") and v not in (None, ())}
                for i in self.items
            ],
            "eligible_but_enrolment_closed": [
                {"scheme": i.scheme_name, "beneficiary": i.beneficiary, "note": i.enrolment_note} for i in self.closed
            ],
            "conflicts": self.conflicts,
            "unlocks": [
                {"for": u.member_name, "do": u.text, "unlocks": u.scheme_names, "type": u.kind} for u in self.unlocks
            ],
            "questions_to_ask_next": self.questions,
            "totals": self.totals,
            "roadmap": [s.to_dict() for s in self.roadmap],
        }


class HouseholdPlanner:
    def __init__(self, rulebook: RuleBook, docs: list[SchemeDoc]):
        self.rulebook = rulebook
        self.meta: dict[str, SchemeMeta] = {d.meta.id: d.meta for d in docs}

    # ------------------------------------------------------------------ evaluation
    def available(self, state: str | None) -> list[str]:
        return [sid for sid, m in self.meta.items() if m.state == "ALL" or (state and m.state == state)]

    def evaluate(self, hh: Household) -> dict[str, dict[str, EligibilityResult]]:
        sids = self.available(hh.shared.get("state"))
        return {
            mk: {sid: self.rulebook.check(sid, hh.profile_for(mk), who=m.name) for sid in sids}
            for mk, m in hh.members.items()
        }

    # ------------------------------------------------------------------ planning
    def plan(self, hh: Household) -> Plan:
        from .roadmap import build_roadmap

        results = self.evaluate(hh)
        items: list[PlanItem] = []
        for sid in self.available(hh.shared.get("state")):
            meta = self.meta[sid]
            winners = [(mk, results[mk][sid]) for mk in hh.members if results[mk][sid].status in GOOD]
            if not winners:
                continue
            if meta.scope == "household":
                winners = [min(winners, key=lambda w: self._household_rank(hh, w))]
            items.extend(self._item(hh, mk, sid, res) for mk, res in winners)

        conflicts = self._resolve_conflicts(items)
        closed = [i for i in items if not i.enrolment_open]
        open_items = [i for i in items if i.enrolment_open]
        unlocks = self._near_misses(hh, results, {(i.member_key, i.scheme_id) for i in items},
                                    {i.scheme_id for i in items if i.scope == "household"})
        asked = self._questions(hh, results, {i.scheme_id for i in items})
        plan = Plan(
            members=[m.name for m in hh.members.values()],
            items=open_items,
            closed=closed,
            conflicts=conflicts,
            unlocks=unlocks,
            questions=[q for q, _ in asked],
            question_fields=[f for _, f in asked],
            totals=self._totals(open_items),
            roadmap=[],
            results=results,
        )
        plan.roadmap = build_roadmap(plan, hh, self.meta)
        return plan

    def _household_rank(self, hh: Household, w: tuple[str, EligibilityResult]) -> tuple:
        mk, res = w
        facts = hh.members[mk].facts
        return (facts.get("is_family_head") is not True, res.status != "eligible", -(facts.get("age") or 0), mk)

    def _item(self, hh: Household, mk: str, sid: str, res: EligibilityResult) -> PlanItem:
        meta = self.meta[sid]
        b = meta.benefit
        annual = b.annual_inr if b else None
        if b and b.variants:
            known = hh.profile_for(mk).known()
            for v in b.variants:
                if evaluate(v.when, known).value is Tri.TRUE:
                    annual = v.annual_inr
        household_scope = meta.scope == "household"
        return PlanItem(
            scheme_id=sid,
            scheme_name=meta.name,
            member_key=mk,
            beneficiary=f"Household (through {hh.members[mk].name})" if household_scope else hh.members[mk].name,
            status=res.status,
            scope=meta.scope,
            kind=b.kind if b else None,
            annual_inr=annual,
            amount_inr=b.amount_inr if b else None,
            note=b.note if b else None,
            enrolment_open=meta.enrolment == "open",
            enrolment_note=meta.enrolment_note,
            apply_via=meta.apply_via,
            documents=meta.documents,
            deadline=meta.deadline,
        )

    def _resolve_conflicts(self, items: list[PlanItem]) -> list[str]:
        notes = []
        by_member: dict[str | None, list[PlanItem]] = defaultdict(list)
        for i in items:
            by_member[i.member_key].append(i)
        for group in by_member.values():
            ids = {i.scheme_id: i for i in group}
            for i in group:
                for other in self.meta[i.scheme_id].conflicts_with:
                    if other in ids and i.scheme_id < other:
                        a, b = i, ids[other]
                        msg = (f"{a.beneficiary} qualifies for both {a.scheme_name} and {b.scheme_name}, "
                               "but they can't be combined. Choose the one that pays more for the actual course fees.")
                        a.conflict_note = b.conflict_note = "choose one: can't be combined"
                        notes.append(msg)
        return notes

    def _totals(self, items: list[PlanItem]) -> dict[str, Any]:
        def pick(status: tuple[str, ...]) -> int:
            return sum(i.annual_inr or 0 for i in items if i.kind == "cash" and i.status in status and not i.conflict_note)

        # For each member's conflict pair only the larger known amount can be counted.
        best: dict[str | None, int] = {}
        for i in items:
            if i.kind == "cash" and i.conflict_note and i.annual_inr:
                best[i.member_key] = max(best.get(i.member_key, 0), i.annual_inr)
        conflict_best = sum(best.values())
        return {
            "annual_cash_inr_confirmed": pick(("eligible",)),
            "annual_cash_inr_likely": pick(("likely_eligible",)) + conflict_best,
            "annual_cash_inr_total": pick(GOOD) + conflict_best,
            "one_time_inr": sum(i.amount_inr or 0 for i in items if i.kind == "one_time"),
            "health_and_insurance_cover": [
                {"scheme": i.scheme_name, "for": i.beneficiary, "amount_inr": i.amount_inr}
                for i in items if i.kind == "cover"
            ],
            "credit_access": [
                {"scheme": i.scheme_name, "for": i.beneficiary, "up_to_inr": i.amount_inr}
                for i in items if i.kind == "loan"
            ],
            "other_benefits": [
                {"scheme": i.scheme_name, "for": i.beneficiary, "what": i.note}
                for i in items if i.kind in ("pension", "savings", "in_kind")
                or (i.kind == "cash" and i.annual_inr is None)
            ],
        }

    # ------------------------------------------------------------------ near-miss analysis
    def _near_misses(self, hh: Household, results, selected: set, household_taken: set[str]) -> list[Unlock]:
        cfg = load_actions()
        found: dict[tuple[str, str], Unlock] = {}
        for mk, m in hh.members.items():
            base = hh.profile_for(mk)
            known = base.known()
            for sid, res in results[mk].items():
                meta = self.meta[sid]
                if res.status != "not_eligible" or meta.enrolment != "open":
                    continue
                if meta.scope == "household" and sid in household_taken:
                    continue
                for kind, entries in (("action", cfg["actions"]), ("milestone", cfg["milestones"])):
                    for key, spec in entries.items():
                        if evaluate(spec["applies_if"], known).value is not Tri.TRUE:
                            continue
                        if self._check_with(sid, base, spec["set"], m.name) in GOOD:
                            self._add(found, kind, key, mk, m.name, spec["text"], sid, meta.name)
                age = known.get("age")
                if age is not None:
                    for threshold in sorted(_age_thresholds(self.rulebook.rules[sid]["rule"])):
                        gap = threshold - age
                        if 0 < gap <= cfg["age_horizon_years"]:
                            if self._check_with(sid, base, {"age": threshold}, m.name) in GOOD:
                                text = f"At age {threshold} (in {gap} year{'s' if gap > 1 else ''})"
                                self._add(found, "age", f"age_{threshold}", mk, m.name, text, sid, meta.name)
                            break
        order = {"action": 0, "milestone": 1, "age": 2}
        return sorted(found.values(), key=lambda u: (order[u.kind], -len(u.scheme_ids), u.member_name))

    def _check_with(self, sid: str, base: Profile, changes: dict, who: str) -> str:
        p = Profile.model_validate({**base.known(), **changes})
        return self.rulebook.check(sid, p, who=who).status

    @staticmethod
    def _add(found, kind, key, mk, name, text, sid, sname) -> None:
        u = found.setdefault((mk, key), Unlock(kind, key, mk, name, text))
        if sid not in u.scheme_ids:
            u.scheme_ids.append(sid)
            u.scheme_names.append(sname)

    # ------------------------------------------------------------------ question ranking
    def _questions(self, hh: Household, results, decided: set[str], limit: int = 5) -> list[tuple[str, str]]:
        """Ask first about the facts that would settle the most still-undecided schemes.

        A personal fact missing for several members becomes one question naming them all.
        """
        if not hh.members:
            return [("Who is in your family? Tell me each person's name or relation, age and gender.", "members")]
        counts: Counter = Counter()
        people: dict[str, list[str]] = defaultdict(list)
        for mk, m in hh.members.items():
            for sid, res in results[mk].items():
                if sid in decided or res.status != "needs_info":
                    continue
                for f in res.missing_fields:
                    if not worth_asking(f, m.facts):
                        continue
                    counts[f] += 1
                    if f not in HOUSEHOLD_FIELDS and f != "family_has_disabled_member" and m.name not in people[f]:
                        people[f].append(m.name)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        out = []
        if not hh.shared.get("state"):
            # Without a state, the state's own schemes are never checked, so no rule asks for it: ask first.
            out.append((FIELD_QUESTIONS["state"], "state"))
            ranked = ranked[: limit - 1]
        for f, _ in ranked:
            names = people.get(f)
            if not names:
                out.append((FIELD_QUESTIONS[f], f))
            elif len(names) == 1:
                out.append((question_for(f, names[0]), f))
            else:
                names = ["you" if n.lower() == "self" else n for n in names]
                listed = ", ".join(names[:-1]) + " and " + names[-1]
                out.append((f"For {listed}: {question_for(f, 'each person')}", f))
        return out


def _age_thresholds(node: dict) -> set[int]:
    if "field" in node:
        return {node["value"]} if node["field"] == "age" and node["op"] == "gte" else set()
    kids = node.get("all") or node.get("any") or ([node["not"]] if "not" in node else [])
    out: set[int] = set()
    for k in kids:
        out |= _age_thresholds(k)
    return out
