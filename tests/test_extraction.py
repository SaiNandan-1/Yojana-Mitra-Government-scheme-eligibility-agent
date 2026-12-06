"""The evidence gate and income check: only facts the user actually stated are saved."""

import json
from pathlib import Path

import pytest

from conftest import form
from yojana_mitra.extraction import apply, build_schema, check_income, gate, money_candidates
from yojana_mitra.profile import Household

ARJUN = "I'm Arjun, 19, in first year of B.E. I studied Class 6 to 12 in a government school and was in the top 80 percentile in Class 12. We're SC, family income ₹2.2 lakh. I have a bank account."


def _arjun_form(**household):
    return form(household={"state": "Tamil Nadu", "category": "sc", "annual_family_income": 220000, **household},
                members=[{"name": "Arjun", "relation": "self", "age": 19, "gender": "male", "occupation": "student",
                          "education_level": "undergraduate", "studied_govt_school_6_to_12": True,
                          "class12_top_80_percentile": True, "has_bank_account": True}])


def test_schema_is_one_object_with_typed_fields():
    s = build_schema()
    assert s["required"] == ["household", "members", "remove_members", "question", "off_topic"]
    member = s["properties"]["members"]["items"]["properties"]
    assert member["age"] == {"type": "integer"} and "undergraduate" in member["education_level"]["enum"]
    assert "family_has_disabled_member" not in s["properties"]["household"]["properties"]  # derived, never asked


def test_stated_facts_are_kept():
    ex = gate(_arjun_form(), ARJUN, Household(), set())
    assert ex.shared == {"category": "sc", "annual_family_income": 220000}
    assert ex.members[0]["age"] == 19 and ex.members[0]["education_level"] == "undergraduate"
    # "Tamil Nadu" isn't in the message, so the state is not assumed
    assert "state (not stated)" in ex.dropped


def test_guesses_are_dropped():
    raw = _arjun_form(is_bpl=False, owns_four_wheeler=False, has_lpg_connection=True)
    raw["members"][0].update(is_pregnant_or_lactating=False, wants_business_loan=False)
    raw["members"].append({"name": "Murugan", "age": 58})  # copied from the prompt's example, not the message
    ex = gate(raw, ARJUN, Household(), set())
    assert set(ex.shared) == {"category", "annual_family_income"}
    assert "is_pregnant_or_lactating" not in ex.members[0] and "wants_business_loan" not in ex.members[0]
    assert [m["name"] for m in ex.members] == ["Arjun"]


def test_age_must_be_in_the_message():
    ex = gate(form(members=[{"name": "self", "age": 40}]), "I'm a farmer", Household(), set())
    assert "age" not in ex.members[0]


def test_answer_to_our_question_is_accepted():
    hh = Household()
    hh.upsert_member("Kamala", "self", {"age": 81})
    ex = gate(form(household={"is_bpl": True}), "yes", hh, {"is_bpl"})
    assert ex.shared == {"is_bpl": True}
    ex = gate(form(household={"is_bpl": True}), "yes", hh, set())  # not something we asked
    assert ex.shared == {}


def test_city_implies_tamil_nadu():
    ex = gate(form(household={"state": "Tamil Nadu", "residence": "urban"}), "We live in Chennai", Household(), set())
    assert ex.shared == {"state": "Tamil Nadu", "residence": "urban"}


def test_unknown_values_are_ignored():
    ex = gate(form(household={"category": "unknown", "state": ""}), "I don't know our caste", Household(), set())
    assert ex.shared == {}


@pytest.mark.parametrize("text,expected", [
    ("income ₹2.2 lakh", [220000]),
    ("about 1.1 lakh a year", [110000]),
    ("we earn 15,000 a month", [180000]),
    ("Rs. 95000 per year", [95000]),
    ("18L", [1800000]),
    ("I'm 34 and my son is 7", []),
    ("2,20,000", [220000]),
])
def test_money_candidates(text, expected):
    assert money_candidates(text) == expected


def test_income_check_prefers_the_text():
    assert check_income(220000, "₹2.2 lakh") == 220000
    assert check_income(22000, "₹2.2 lakh") == 220000  # model slipped a digit: the parser wins
    assert check_income(220000, "income is two lakh") is None  # no number to check against: not saved
    assert check_income(50000, "1 lakh or maybe 2 lakh") is None  # ambiguous and no match: not saved


def test_apply_reports_saved_and_rejected():
    hh = Household()
    ex = gate(_arjun_form(), ARJUN, hh, set())
    ex.members[0]["age"] = 190  # passes the gate only if "190" were in the text; force a validation error
    result = apply(ex, hh)
    assert any("annual family income: 220000" in s for s in result.saved)
    assert any("age" in r for r in result.rejected) and "age" not in hh.members["arjun"].facts


def test_self_is_renamed_not_duplicated():
    hh = Household()
    apply(gate(form(members=[{"name": "self", "relation": "self", "age": 34}]), "I'm 34", hh, set()), hh)
    apply(gate(form(members=[{"name": "Lakshmi", "relation": "self"}]), "my name is Lakshmi", hh, set()), hh)
    assert list(hh.members) == ["lakshmi"] and hh.members["lakshmi"].facts["age"] == 34


def test_removal_needs_a_known_member_named_in_the_message():
    hh = Household()
    hh.upsert_member("Divya", "daughter", {"age": 7})
    assert gate(form(remove=["Divya"]), "remove Divya", hh, set()).removals == ["Divya"]
    assert gate(form(remove=["Divya"]), "hello", hh, set()).removals == []
    assert gate(form(remove=["Ravi"]), "remove Ravi", hh, set()).removals == []


# The test-family messages from the user guide, with a perfectly filled form taken from examples/*.json.
# The gate must keep every fact the message states and drop only the ones it doesn't mention.
FAMILY_MESSAGES = {
    'chennai_auto_driver': "We live in Chennai. My husband Ravi is 38 and drives his own auto, and he wants a loan to expand his business. I'm Lakshmi, 34, a homemaker, and I'm currently breastfeeding. Our daughter Divya is 7. Family income is ₹1.8 lakh a year, we're OBC, we have a BPL ration card, we live in a kutcha house and have no LPG connection. Both of us have bank accounts.", 'salem_grandmother': "I'm Kamala, 81, a widow living alone in a village near Salem. My income is about ₹60,000 a year. I have a BPL card, a pucca house, gas connection and a bank account.", 'sc_engineering_student': "I'm Arjun, 19, in first year of B.E. I studied Class 6 to 12 in a government school and was in the top 80 percentile in Class 12. We're SC, family income ₹2.2 lakh. I have a bank account.", 'thanjavur_potter_family': "We're a potter family in a village in Thanjavur. Senthil, 45, makes pots; he has a bank account and no existing loans. His wife Meena, 41, is the family head and a homemaker, and she doesn't have a bank account. Our son Karthik is 16, in Class 11 at a government school, and has studied in government schools since Class 6. Income ₹95,000, MBC, BPL card, kutcha house, we have gas but no farmland.", 'coimbatore_it_couple': 'My wife Priya (30) and I (Vikram, 32) both work in private IT companies in Coimbatore. We earn ₹18 lakh a year, pay income tax, own a house and a car. My father, 71 and retired, lives with us.',
    'tailoring_entrepreneur': "I'm Anitha, 29, SC, living in Madurai city. I'm a tailor and want a loan to start my own tailoring unit. Family income ₹2.4 lakh, I have a bank account and no previous government loans.", 'kerala_couple': 'We live in a village in Kerala. Thomas is 62 and Mary is 72. Income ₹90,000, BPL card, both have bank accounts.',
}
NOT_IN_MESSAGE = {
    "chennai_auto_driver": {"is_income_tax_payer", "govt_employee_in_family", "owns_four_wheeler", "Lakshmi.govt_employee_self"},
    "salem_grandmother": {"is_income_tax_payer", "govt_employee_in_family", "owns_four_wheeler", "Kamala.is_family_head"},
    "sc_engineering_student": {"state", "residence", "is_income_tax_payer"},
    "thanjavur_potter_family": {"is_income_tax_payer", "owns_four_wheeler"},
    "coimbatore_it_couple": {"govt_employee_in_family", "Vikram.has_bank_account", "Priya.has_bank_account",
                             "Appa.has_bank_account"},
    "tailoring_entrepreneur": {"is_income_tax_payer", "owns_four_wheeler"},
    "kerala_couple": set(),
}


@pytest.mark.parametrize("key", sorted(FAMILY_MESSAGES))
def test_gate_keeps_what_test_families_say(key):
    d = json.loads((Path(__file__).resolve().parents[1] / "examples" / f"{key}.json").read_text())
    ex = gate(form(household=d["household"], members=d["members"]), FAMILY_MESSAGES[key], Household(), set())
    assert {x.split(" (")[0] for x in ex.dropped} == NOT_IN_MESSAGE[key]


@pytest.mark.parametrize("raw", [{}, {"household": "x", "members": "Ravi", "remove_members": "Ravi", "question": 5},
                                 {"members": [None, 3, {"name": ""}, {"age": 30}]}])
def test_malformed_forms_save_nothing(raw):
    hh = Household()
    hh.upsert_member("Ravi", "husband", {"age": 38})
    ex = gate(raw, "remove Ravi, he is 30", hh, set())
    assert not ex.has_facts and ex.question == ""
