"""Citizen and household data model.

A household has shared facts (state, income, ration card, house...) and members
with personal facts (age, gender, studies...). The rule engine evaluates a flat
``Profile`` = shared facts + one member's facts + facts derived from the whole
household (for example "someone in the family has a disability").

Every field is optional: the agent fills them in gradually and the rule engine
treats a missing field as UNKNOWN. Values are validated strictly because they
come from the model's extraction form, which is untrusted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

STATES_AND_UTS = (
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
)
_STATE_ALIASES = {
    "orissa": "Odisha", "pondicherry": "Puducherry", "nct of delhi": "Delhi", "new delhi": "Delhi",
    "j&k": "Jammu and Kashmir", "jammu & kashmir": "Jammu and Kashmir", "up": "Uttar Pradesh",
    "mp": "Madhya Pradesh", "tn": "Tamil Nadu", "tamilnadu": "Tamil Nadu", "wb": "West Bengal",
}

Occupation = Literal[
    "farmer", "student", "salaried_govt", "salaried_private", "self_employed", "artisan",
    "daily_wage_worker", "homemaker", "unemployed", "retired", "other",
]
EducationLevel = Literal["none", "school_upto_10", "class_11_12", "iti", "diploma", "undergraduate", "postgraduate"]


# Small models often say "SC", "BC", "B.E." or "₹2.2 lakh"; accept those instead of rejecting the fact.
_CHOICE_ALIASES = {"bc": "obc", "backward_class": "obc", "mbc_dnc": "mbc", "dnc": "mbc", "oc": "general",
                   "open": "general", "gen": "general", "village": "rural", "city": "urban", "town": "urban",
                   "m": "male", "f": "female", "man": "male", "woman": "female"}
_MONEY_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|l|crores?|cr|k|thousand)?$")
_MONEY_UNITS = {"lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "l": 100_000,
                "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000, "k": 1_000, "thousand": 1_000}


def parse_inr(text: str) -> int | str:
    """'₹2.2 lakh' → 220000, '2,20,000' → 220000, '18L' → 1800000. Returns the input if it can't be parsed."""
    t = text.lower().replace("₹", "").replace("rs.", "").replace("rs", "").replace("inr", "").replace(",", "")
    t = re.sub(r"\s*(per|a|/)\s*(year|annum|yr)$", "", t.strip()).strip()
    m = _MONEY_RE.match(t)
    if not m:
        return text
    return int(round(float(m.group(1)) * _MONEY_UNITS.get(m.group(2) or "", 1)))


class Profile(BaseModel):
    """Flat view used by the rule engine: one person + their household."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # --- household-level
    state: str | None = None
    residence: Literal["rural", "urban"] | None = None
    annual_family_income: int | None = Field(default=None, ge=0, le=1_000_000_000)
    category: Literal["general", "obc", "mbc", "sc", "st", "ews"] | None = None
    is_bpl: bool | None = None
    owns_pucca_house: bool | None = None
    has_lpg_connection: bool | None = None
    owns_agricultural_land: bool | None = None
    is_income_tax_payer: bool | None = None
    govt_employee_in_family: bool | None = None
    is_professional: bool | None = None
    owns_four_wheeler: bool | None = None
    family_has_disabled_member: bool | None = None  # derived from members
    # --- person-level
    age: int | None = Field(default=None, ge=0, le=120)
    gender: Literal["female", "male", "other"] | None = None
    occupation: Occupation | None = None
    education_level: EducationLevel | None = None
    has_bank_account: bool | None = None
    govt_employee_self: bool | None = None
    disability_percent: int | None = Field(default=None, ge=0, le=100)
    is_pregnant_or_lactating: bool | None = None
    class12_top_80_percentile: bool | None = None
    studied_govt_school_6_to_12: bool | None = None
    artisan_trade: bool | None = None
    availed_govt_business_loan_5y: bool | None = None
    wants_business_loan: bool | None = None
    business_stage: Literal["new", "existing"] | None = None
    is_family_head: bool | None = None

    @field_validator("annual_family_income", mode="before")
    @classmethod
    def _parse_income(cls, v: Any) -> Any:
        return parse_inr(v) if isinstance(v, str) else v

    @field_validator("category", "residence", "gender", "occupation", "education_level", "business_stage",
                     mode="before")
    @classmethod
    def _normalise_choice(cls, v: Any) -> Any:
        if not isinstance(v, str):
            return v
        key = re.sub(r"[\s\-/.]+", "_", v.strip().lower()).strip("_")
        return _CHOICE_ALIASES.get(key, key)

    @field_validator("state", mode="before")
    @classmethod
    def _normalise_state(cls, v: Any) -> Any:
        if v is None:
            return v
        if not isinstance(v, str):
            raise ValueError("state must be a string")
        key = " ".join(v.strip().split()).lower()
        if key in _STATE_ALIASES:
            return _STATE_ALIASES[key]
        for s in STATES_AND_UTS:
            if s.lower() == key:
                return s
        raise ValueError(f"unknown state/UT {v!r}")

    def known(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


FIELD_NAMES = tuple(Profile.model_fields)
DERIVED_FIELDS = ("family_has_disabled_member",)
HOUSEHOLD_FIELDS = (
    "state", "residence", "annual_family_income", "category", "is_bpl", "owns_pucca_house", "has_lpg_connection",
    "owns_agricultural_land", "is_income_tax_payer", "govt_employee_in_family", "is_professional", "owns_four_wheeler",
)
MEMBER_FIELDS = tuple(f for f in FIELD_NAMES if f not in HOUSEHOLD_FIELDS and f not in DERIVED_FIELDS)

# Plain-language question for each field, used when the rule engine reports it missing.
FIELD_QUESTIONS: dict[str, str] = {
    "state": "Which state or union territory does the family live in?",
    "residence": "Does the family live in a village (rural) or a town/city (urban)?",
    "annual_family_income": "What is the family's total annual income in rupees (approximately)?",
    "category": "Which community category does the family belong to: General, OBC, MBC, SC, ST or EWS?",
    "is_bpl": "Does the family have a BPL, Antyodaya (AAY) or priority-household ration card?",
    "owns_pucca_house": "Does anyone in the family own a pucca (permanent) house anywhere in India?",
    "has_lpg_connection": "Does the household already have an LPG gas connection?",
    "owns_agricultural_land": "Does the family own agricultural land in its name?",
    "is_income_tax_payer": "Does anyone in the family pay income tax?",
    "govt_employee_in_family": "Is anyone in the family a serving or retired government employee or pensioner?",
    "is_professional": "Is anyone in the family a registered doctor, engineer, lawyer, chartered accountant or architect?",
    "owns_four_wheeler": "Does the family own a four-wheeler (car or jeep; tractors don't count)?",
    "family_has_disabled_member": "Does anyone in the family have a certified disability?",
    "age": "How old is {who}?",
    "gender": "Is {who} female, male or other?",
    "occupation": "What is {who}'s main occupation (farmer, student, self-employed, artisan, homemaker, salaried...)?",
    "education_level": "Is {who} studying now? If yes, which course or class?",
    "has_bank_account": "Does {who} have a savings bank or post office account?",
    "govt_employee_self": "Is {who} in regular government or PSU employment?",
    "disability_percent": "Does {who} have a certified disability? If yes, what percentage?",
    "is_pregnant_or_lactating": "Is {who} currently pregnant or breastfeeding a young child?",
    "class12_top_80_percentile": "Were {who}'s Class 12 board marks in the top 20% (above the 80th percentile) of the stream?",
    "studied_govt_school_6_to_12": "Did {who} study from Class 6 to Class 12 in a government school?",
    "artisan_trade": "Does {who} work with hands and tools in a traditional trade (carpenter, tailor, potter, blacksmith, goldsmith, cobbler, mason, barber, washerman...)?",
    "availed_govt_business_loan_5y": "Has {who} taken a PMEGP, PM SVANidhi or Mudra loan in the last 5 years that is not fully repaid?",
    "wants_business_loan": "Does {who} want a loan to start or grow a business?",
    "business_stage": "Is {who}'s business new (first venture) or already running?",
    "is_family_head": "Is {who} the head of the family on the ration card (or the wife of the head)?",
}
if set(FIELD_QUESTIONS) != set(FIELD_NAMES):  # pragma: no cover - developer error
    raise RuntimeError("every profile field needs a question")

MAX_MEMBERS = 12
_KEY_RE = re.compile(r"[^a-z0-9]+")


def member_key(name: str) -> str:
    key = _KEY_RE.sub("_", (name or "").strip().lower()).strip("_")[:30]
    if not key:
        raise ValueError("member name must contain letters or digits")
    return key


def _validate_value(field_name: str, value: Any, current: dict[str, Any]) -> Any:
    """Validate one value through the Profile model; returns the normalised value."""
    trial = {**{k: v for k, v in current.items() if k in FIELD_NAMES}, field_name: value}
    return Profile.model_validate(trial).model_dump()[field_name]


# Field names small models invent → the real field.
FIELD_ALIASES = {
    "income": "annual_family_income", "family_income": "annual_family_income", "annual_income": "annual_family_income",
    "household_income": "annual_family_income", "yearly_income": "annual_family_income",
    "community_category": "category", "community": "category", "caste": "category", "caste_category": "category",
    "social_category": "category", "bpl": "is_bpl", "has_bpl_card": "is_bpl", "bpl_card": "is_bpl",
    "location": "residence", "area": "residence", "lpg": "has_lpg_connection", "has_lpg": "has_lpg_connection",
    "pucca_house": "owns_pucca_house", "owns_land": "owns_agricultural_land", "income_tax_payer": "is_income_tax_payer",
    "education": "education_level", "studies": "education_level", "job": "occupation", "work": "occupation",
    "bank_account": "has_bank_account", "pregnant": "is_pregnant_or_lactating", "family_head": "is_family_head",
}


def canonical_field(name: str) -> str:
    key = name.strip().lower().replace(" ", "_")
    return FIELD_ALIASES.get(key, key)


def _canonical_updates(updates: dict[str, Any]) -> dict[str, Any]:
    """Rename alias keys; a value given under the real field name always wins over an alias."""
    out = {k: v for k, v in updates.items() if canonical_field(k) == k}
    for k, v in updates.items():
        out.setdefault(canonical_field(k), v)
    return out


@dataclass
class Member:
    key: str
    name: str
    relation: str | None = None
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class Household:
    shared: dict[str, Any] = field(default_factory=dict)
    members: dict[str, Member] = field(default_factory=dict)

    # ------------------------------------------------------------------ updates
    def update_shared(self, updates: dict[str, Any]) -> dict[str, str]:
        errors: dict[str, str] = {}
        for k, v in _canonical_updates(updates).items():
            if k not in HOUSEHOLD_FIELDS:
                errors[k] = "not a household field" if k in FIELD_NAMES else "unknown field"
                continue
            try:
                self.shared[k] = _validate_value(k, v, self.shared)
            except ValidationError as exc:
                errors[k] = exc.errors()[0].get("msg", "invalid value")
        return errors

    def upsert_member(self, name: str, relation: str | None, updates: dict[str, Any]) -> tuple[str, dict[str, str]]:
        key = member_key(name)
        if key not in self.members:
            if len(self.members) >= MAX_MEMBERS:
                raise ValueError(f"a household can have at most {MAX_MEMBERS} members")
            self.members[key] = Member(key=key, name=name.strip()[:40], relation=(relation or None))
        m = self.members[key]
        if relation:
            m.relation = relation.strip()[:30]
        errors: dict[str, str] = {}
        for k, v in _canonical_updates(updates).items():
            if k not in MEMBER_FIELDS:
                errors[k] = "household field: set it under 'household'" if k in HOUSEHOLD_FIELDS else "unknown field"
                continue
            try:
                m.facts[k] = _validate_value(k, v, m.facts)
            except ValidationError as exc:
                errors[k] = exc.errors()[0].get("msg", "invalid value")
        return key, errors

    def remove_member(self, name: str) -> bool:
        return self.members.pop(member_key(name), None) is not None

    # ------------------------------------------------------------------ views
    def derived(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        pct = [m.facts.get("disability_percent") for m in self.members.values()]
        if any(p is not None and p >= 40 for p in pct):
            out["family_has_disabled_member"] = True
        elif self.members and all(p is not None for p in pct):
            out["family_has_disabled_member"] = False
        if any(m.facts.get("govt_employee_self") is True for m in self.members.values()):
            out["govt_employee_in_family"] = True  # a member's own job implies the family flag
        return out

    def profile_for(self, key: str) -> Profile:
        m = self.members[key]
        data = {**self.shared, **self.derived(), **m.facts}
        return Profile.model_validate({k: v for k, v in data.items() if v is not None})

    def summary(self) -> dict[str, Any]:
        return {
            "household": {**self.shared, **self.derived()},
            "members": [
                {"name": m.name, "relation": m.relation, **m.facts} for m in self.members.values()
            ],
        }
