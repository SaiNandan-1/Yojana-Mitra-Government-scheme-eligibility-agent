"""Application roadmap: turns a benefit plan into an ordered list of visits.

Order of work:
1. Actions that unlock other schemes (e.g. open bank accounts) come first, and the
   schemes they unlock at the same place are applied for in the same visit.
2. Certificates and documents are gathered next, in dependency order
   (Aadhaar → ration card → income/community certificates), grouped so that
   everything available at an e-Sevai centre is done in one trip.
3. Applications are grouped by where they are made (bank, e-Sevai, hospital,
   college...), so the family makes as few trips as possible.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING

from .profile import Household

if TYPE_CHECKING:  # pragma: no cover
    from .corpus import SchemeMeta
    from .planner import Plan


@lru_cache(maxsize=1)
def load_catalog() -> dict:
    return json.loads(resources.files("yojana_mitra.data").joinpath("documents.json").read_text("utf-8"))


@dataclass
class Step:
    number: int
    title: str
    where: str
    tasks: list[str] = field(default_factory=list)
    bring: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v}


def ordered_documents(doc_ids: set[str]) -> list[str]:
    """All documents needed, including prerequisites, in dependency order (stable topological sort)."""
    docs = load_catalog()["documents"]
    seen: list[str] = []
    visiting: set[str] = set()

    def visit(d: str) -> None:
        if d in seen:
            return
        if d in visiting:  # pragma: no cover - catalogue is validated by tests
            raise ValueError(f"document dependency cycle at {d}")
        visiting.add(d)
        for req in docs[d]["requires"]:
            visit(req)
        visiting.discard(d)
        seen.append(d)

    for d in sorted(doc_ids):
        visit(d)
    return seen


def inr(n: int | None) -> str:
    """Indian digit grouping: 120000 -> ₹1,20,000."""
    if n is None:
        return ""
    s = str(int(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        s = f"{head},{tail}"
    return f"₹{s}"


ESEVAI_DOCS = {"income_certificate", "community_certificate", "nativity_certificate"}


def build_roadmap(plan: Plan, hh: Household, meta: dict[str, SchemeMeta]) -> list[Step]:
    catalog = load_catalog()
    docs, channels = catalog["documents"], catalog["channels"]
    steps: list[Step] = []

    # 1. Unlocking actions (bank accounts) + what they unlock at the bank in the same visit.
    bank_unlocks = [u for u in plan.unlocks if u.key == "open_bank_account"]
    if bank_unlocks:
        tasks = []
        for u in bank_unlocks:
            tasks.append(f"Open a zero-balance PM Jan Dhan account for {u.member_name}")
            bank_now = [n for sid, n in zip(u.scheme_ids, u.scheme_names) if meta[sid].apply_via == "bank"]
            if bank_now:
                tasks.append(f"In the same visit, enrol {u.member_name} in: {', '.join(bank_now)}")
        steps.append(Step(0, "Open bank accounts first", channels["bank"]["name"], tasks, [docs["aadhaar"]["name"]],
                          ["Most schemes pay by Direct Benefit Transfer, so an Aadhaar-linked account comes first."]))

    # 2. Documents, in dependency order.
    needed: set[str] = set()
    for i in plan.items:
        needed |= set(i.documents)
    needed.discard("bank_account")  # handled as an action or already held
    ordered = ordered_documents(needed)
    esevai = [d for d in ordered if d in ESEVAI_DOCS]
    others = [d for d in ordered if d not in ESEVAI_DOCS]
    if others:
        tasks = [f"{docs[d]['name']}: {docs[d]['get_at']}" for d in others]
        steps.append(Step(0, "Collect the documents you'll need", "Various (see each item)", tasks,
                          notes=["Skip anything you already have. Keep photocopies and the originals together."]))
    if esevai:
        steps.append(Step(0, "Get certificates in one e-Sevai visit", channels["csc"]["name"],
                          [f"Apply for the {docs[d]['name'].lower()} (e-Sevai service {docs[d]['esevai_code']})" for d in esevai],
                          [docs["aadhaar"]["name"], docs["ration_card"]["name"]],
                          ["Certificates are issued after Revenue Department verification, so start early."]))

    # 3. Applications grouped by channel, in a sensible visit order.
    opened_in_step1 = {u.member_key for u in bank_unlocks}
    by_channel: dict[str, list] = defaultdict(list)
    for i in plan.items:
        if i.scheme_id == "pmjdy" and i.member_key in opened_in_step1:
            continue  # the Jan Dhan account is already opened in step 1
        by_channel[i.apply_via or "online_portal"].append(i)
    for ch in sorted(by_channel, key=lambda c: channels.get(c, {"order": 99})["order"]):
        group = by_channel[ch]
        tasks = [f"Apply for {i.scheme_name} ({i.beneficiary})" for i in group]
        bring = sorted({docs[d]["name"] for i in group for d in i.documents})
        notes = sorted({i.deadline for i in group if i.deadline})
        if any(i.status == "likely_eligible" for i in group):
            notes.append("Some of these are 'likely eligible': the office makes the final check.")
        steps.append(Step(0, f"Apply at: {channels.get(ch, {'name': ch})['name']}",
                          channels.get(ch, {"name": ch})["name"], tasks, bring, notes))

    for n, s in enumerate(steps, 1):
        s.number = n
    return steps


def render_plan_markdown(plan: Plan) -> str:
    """A printable plan for the family. Contains only engine output and catalogue text, no LLM text."""
    t = plan.totals
    lines = ["# Your benefit plan (Yojana Mitra)", "", f"Family members: {', '.join(plan.members)}", ""]
    lines += ["## Summary",
              f"- Recurring cash support: {inr(t['annual_cash_inr_total'])} a year "
              f"({inr(t['annual_cash_inr_confirmed'])} confirmed, {inr(t['annual_cash_inr_likely'])} pending official checks)",
              f"- One-time grants: {inr(t['one_time_inr'])}"]
    for c in t["health_and_insurance_cover"]:
        lines.append(f"- Cover: {c['scheme']} for {c['for']}, up to {inr(c['amount_inr'])}")
    for c in t["credit_access"]:
        lines.append(f"- Credit: {c['scheme']} for {c['for']}, up to {inr(c['up_to_inr'])}")
    lines += ["", "## Schemes", "", "| Scheme | For | Status | Benefit |", "|---|---|---|---|"]
    for i in plan.items:
        value = f"{inr(i.annual_inr)}/year" if i.annual_inr else (i.note or "")
        status = "Eligible" if i.status == "eligible" else "Likely (official check)"
        lines.append(f"| {i.scheme_name} | {i.beneficiary} | {status} | {value} |")
    if plan.closed:
        lines += ["", "## Eligible but not open for new applications"]
        lines += [f"- {i.scheme_name} ({i.beneficiary}): {i.enrolment_note}" for i in plan.closed]
    if plan.conflicts:
        lines += ["", "## Choose one"] + [f"- {c}" for c in plan.conflicts]
    if plan.unlocks:
        lines += ["", "## How to unlock more"]
        lines += [f"- {u.member_name}: {u.text} → {', '.join(u.scheme_names)}" for u in plan.unlocks]
    lines += ["", "## Step-by-step roadmap"]
    for s in plan.roadmap:
        lines += ["", f"### Step {s.number}. {s.title}"]
        lines += [f"- [ ] {task}" for task in s.tasks]
        if s.bring:
            lines.append(f"- Bring: {', '.join(s.bring)}")
        lines += [f"- Note: {n}" for n in s.notes]
    lines += ["", "---", "_Guidance only. Final eligibility is decided by the scheme authority; confirm on the official portal or at an e-Sevai centre._"]
    return "\n".join(lines)
