"""Offline evaluation: retrieval quality (hit@k, MRR) and eligibility-engine accuracy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources

from .profile import Profile
from .rules import RuleBook
from .store import SchemeStore


def load_eval(name: str) -> list[dict]:
    return json.loads(resources.files("yojana_mitra.data").joinpath("eval", name).read_text("utf-8"))


@dataclass
class RetrievalMetrics:
    n: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    k: int
    misses: list[str] = field(default_factory=list)


def run_retrieval_eval(store: SchemeStore, k: int = 5, max_distance: float = 2.0) -> RetrievalMetrics:
    """For each question, rank schemes by their best passage and find the expected scheme's rank."""
    questions = load_eval("retrieval_questions.json")
    h1 = hk = rr = 0.0
    misses = []
    for item in questions:
        hits = store.search(item["q"], state=item.get("state"), k=k * 3, max_distance=max_distance)
        ranked = list(dict.fromkeys(h.scheme_id for h in hits))[:k]
        if ranked[:1] == [item["scheme"]]:
            h1 += 1
        if item["scheme"] in ranked:
            hk += 1
            rr += 1 / (ranked.index(item["scheme"]) + 1)
        else:
            misses.append(item["q"])
    n = len(questions)
    return RetrievalMetrics(n, h1 / n, hk / n, rr / n, k, misses)


@dataclass
class EligibilityMetrics:
    checks: int
    correct: int
    failures: list[str] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.checks if self.checks else 0.0


def run_eligibility_eval(rulebook: RuleBook) -> EligibilityMetrics:
    cases = load_eval("eligibility_cases.json")
    checks = correct = 0
    failures = []
    for case in cases:
        profile = Profile.model_validate(case["profile"])
        for scheme_id, expected in case["expect"].items():
            checks += 1
            got = rulebook.check(scheme_id, profile).status
            if got == expected:
                correct += 1
            else:
                failures.append(f"{case['name']} / {scheme_id}: expected {expected}, got {got}")
    return EligibilityMetrics(checks, correct, failures)


@dataclass
class HouseholdMetrics:
    cases: int
    checks: int
    correct: int
    failures: list[str] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.checks if self.checks else 0.0


def household_from_dict(data: dict):
    from .profile import Household

    hh = Household()
    errors = hh.update_shared(data.get("household", {}))
    for m in data.get("members", []):
        facts = {k: v for k, v in m.items() if k not in ("name", "relation")}
        _, errs = hh.upsert_member(m["name"], m.get("relation"), facts)
        errors.update(errs)
    if errors:
        raise ValueError(f"invalid household data: {errors}")
    return hh


def run_household_eval(planner) -> HouseholdMetrics:
    """Checks beneficiary selection, one-per-family rules, conflicts, closed enrolment, unlocks and totals."""
    cases = load_eval("household_cases.json")
    m = HouseholdMetrics(len(cases), 0, 0)

    def check(ok: bool, label: str) -> None:
        m.checks += 1
        if ok:
            m.correct += 1
        else:
            m.failures.append(label)

    for case in cases:
        plan = planner.plan(household_from_dict(case))
        got: dict[str, list[str]] = {}
        for i in plan.items:
            got.setdefault(i.scheme_id, []).append(i.member_key)
        for sid, members in case.get("expect_benefits", {}).items():
            check(sorted(got.get(sid, [])) == sorted(members), f"{case['name']}: {sid} → {got.get(sid)} (expected {members})")
        for sid in case.get("expect_not", []):
            check(sid not in got, f"{case['name']}: {sid} should not be in the plan")
        closed = {i.scheme_id for i in plan.closed}
        for sid in case.get("expect_closed", []):
            check(sid in closed, f"{case['name']}: {sid} should be listed as enrolment closed")
        unlocks = {}
        for u in plan.unlocks:
            unlocks.setdefault(u.member_key, set()).update(u.scheme_ids)
        for mk, sids in case.get("expect_unlocks", {}).items():
            check(set(sids) <= unlocks.get(mk, set()), f"{case['name']}: unlocks for {mk} = {unlocks.get(mk)} (expected {sids})")
        if "expect_conflicts" in case:
            check(len(plan.conflicts) == case["expect_conflicts"], f"{case['name']}: {len(plan.conflicts)} conflicts")
        if "expect_annual_cash_total" in case:
            total = plan.totals["annual_cash_inr_total"]
            check(total == case["expect_annual_cash_total"], f"{case['name']}: annual cash {total} (expected {case['expect_annual_cash_total']})")
    return m
