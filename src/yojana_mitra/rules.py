"""Deterministic eligibility engine with three-valued (Kleene) logic.

Each scheme's rule is a small JSON tree (``data/rules.json``). Evaluating it
against a partial profile gives TRUE, FALSE or UNKNOWN:

* FALSE: a known fact rules the person out (``not_eligible``, with the reason);
* UNKNOWN: we can't decide yet (``needs_info``, with the exact fields to ask about);
* TRUE: every condition is met (``eligible``, or ``likely_eligible`` when the
  final decision rests with an official list or a bank appraisal).

The LLM never decides eligibility. It only explains what this engine returns.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from importlib import resources
from typing import Any

from .profile import FIELD_NAMES, FIELD_QUESTIONS, MEMBER_FIELDS, Profile


class Tri(Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


_OPS = {"eq", "ne", "in", "not_in", "gte", "lte", "gt", "lt", "is_true", "is_false"}


@dataclass
class Eval:
    value: Tri
    failed: list[str] = field(default_factory=list)  # reasons that made it FALSE
    missing: list[str] = field(default_factory=list)  # fields that kept it UNKNOWN
    passed: list[str] = field(default_factory=list)  # reasons satisfied


@dataclass(frozen=True)
class EligibilityResult:
    scheme_id: str
    status: str  # eligible | likely_eligible | not_eligible | needs_info
    reasons_met: tuple[str, ...]
    reasons_failed: tuple[str, ...]
    missing_fields: tuple[str, ...]
    questions: tuple[str, ...]
    needs_official_verification: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuleError(ValueError):
    pass


def _leaf(node: dict, profile: dict[str, Any]) -> Eval:
    f, op, reason = node["field"], node["op"], node.get("reason", node["field"])
    v = profile.get(f)
    if v is None:
        return Eval(Tri.UNKNOWN, missing=[f])
    target = node.get("value")
    if op == "eq":
        ok = v == target
    elif op == "ne":
        ok = v != target
    elif op == "in":
        ok = v in target
    elif op == "not_in":
        ok = v not in target
    elif op == "gte":
        ok = v >= target
    elif op == "lte":
        ok = v <= target
    elif op == "gt":
        ok = v > target
    elif op == "lt":
        ok = v < target
    elif op == "is_true":
        ok = v is True
    elif op == "is_false":
        ok = v is False
    else:  # pragma: no cover - validated at load
        raise RuleError(op)
    return Eval(Tri.TRUE, passed=[reason]) if ok else Eval(Tri.FALSE, failed=[reason])


def evaluate(node: dict, profile: dict[str, Any]) -> Eval:
    if "field" in node:
        return _leaf(node, profile)
    if "not" in node:
        inner = evaluate(node["not"], profile)
        flip = {Tri.TRUE: Tri.FALSE, Tri.FALSE: Tri.TRUE, Tri.UNKNOWN: Tri.UNKNOWN}[inner.value]
        return Eval(flip, failed=inner.passed, missing=inner.missing, passed=inner.failed)
    kids = [evaluate(n, profile) for n in (node.get("all") or node.get("any") or [])]
    if "all" in node:
        if any(k.value is Tri.FALSE for k in kids):
            return Eval(Tri.FALSE, failed=[r for k in kids if k.value is Tri.FALSE for r in k.failed])
        if any(k.value is Tri.UNKNOWN for k in kids):
            return Eval(Tri.UNKNOWN, missing=[m for k in kids for m in k.missing],
                        passed=[p for k in kids for p in k.passed])
        return Eval(Tri.TRUE, passed=[p for k in kids for p in k.passed])
    # any
    winners = [k for k in kids if k.value is Tri.TRUE]
    if winners:
        return Eval(Tri.TRUE, passed=winners[0].passed)
    if any(k.value is Tri.UNKNOWN for k in kids):
        return Eval(Tri.UNKNOWN, missing=[m for k in kids for m in k.missing])
    return Eval(Tri.FALSE, failed=[r for k in kids for r in k.failed])


def _validate(node: Any, path: str) -> None:
    if not isinstance(node, dict):
        raise RuleError(f"{path}: node must be an object")
    if "field" in node:
        if node["field"] not in FIELD_NAMES:
            raise RuleError(f"{path}: unknown field {node['field']!r}")
        if node.get("op") not in _OPS:
            raise RuleError(f"{path}: unknown op {node.get('op')!r}")
        if node["op"] not in {"is_true", "is_false"} and "value" not in node:
            raise RuleError(f"{path}: op {node['op']} needs a value")
        return
    keys = {"all", "any", "not"} & set(node)
    if len(keys) != 1:
        raise RuleError(f"{path}: expected exactly one of all/any/not")
    key = keys.pop()
    if key == "not":
        _validate(node["not"], path + ".not")
    else:
        if not isinstance(node[key], list) or not node[key]:
            raise RuleError(f"{path}.{key}: must be a non-empty list")
        for i, child in enumerate(node[key]):
            _validate(child, f"{path}.{key}[{i}]")


@dataclass(frozen=True)
class RuleBook:
    rules: dict[str, dict]

    @classmethod
    def from_json(cls, raw: dict) -> RuleBook:
        rules = {k: v for k, v in raw.items() if not k.startswith("_")}
        for sid, entry in rules.items():
            if set(entry) - {"verify", "rule"} or "rule" not in entry:
                raise RuleError(f"{sid}: entry needs 'rule' and optional 'verify'")
            _validate(entry["rule"], sid)
        return cls(rules)

    def check(self, scheme_id: str, profile: Profile, who: str = "this person") -> EligibilityResult:
        entry = self.rules.get(scheme_id)
        if entry is None:
            raise KeyError(scheme_id)
        ev = evaluate(entry["rule"], profile.known())
        verify = bool(entry.get("verify"))
        missing = tuple(dict.fromkeys(ev.missing))  # de-duplicate, keep order
        status = {
            Tri.TRUE: "likely_eligible" if verify else "eligible",
            Tri.FALSE: "not_eligible",
            Tri.UNKNOWN: "needs_info",
        }[ev.value]
        return EligibilityResult(
            scheme_id=scheme_id,
            status=status,
            reasons_met=tuple(dict.fromkeys(ev.passed)),
            reasons_failed=tuple(dict.fromkeys(ev.failed)),
            missing_fields=missing,
            questions=tuple(question_for(f, who) for f in missing),
            needs_official_verification=verify,
        )


_SECOND_PERSON = (("Is you's", "Is your"), ("is you?", "are you?"), ("Is you ", "Are you "), ("Does you ", "Do you "),
                  ("Has you ", "Have you "), ("you's", "your"))


def question_for(field_name: str, who: str = "this person") -> str:
    q = FIELD_QUESTIONS[field_name]
    if field_name not in MEMBER_FIELDS:
        return q
    if who.strip().lower() in ("self", "me", "you"):  # the user themself, not yet named
        q = q.format(who="you")
        for a, b in _SECOND_PERSON:
            q = q.replace(a, b)
        return q
    return q.format(who=who)


@lru_cache(maxsize=1)
def load_rulebook() -> RuleBook:
    raw = resources.files("yojana_mitra.data").joinpath("rules.json").read_text("utf-8")
    return RuleBook.from_json(json.loads(raw))
