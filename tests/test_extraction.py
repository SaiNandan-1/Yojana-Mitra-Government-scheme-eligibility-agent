"""The evidence gate and income check: only facts the user actually stated are saved."""

import json
from pathlib import Path

import pytest

from conftest import form
from yojana_mitra.extraction import apply, build_schema, check_income, gate, household_flags, money_candidates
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


@pytest.mark.parametrize("text,state", [
    ("I'm Kamala, 81, a widow in a village near Salem.", "Tamil Nadu"),
    ("We live in Chennai", "Tamil Nadu"),
    ("we are from TN", "Tamil Nadu"),
    ("We live in a village in Kerala", "Kerala"),
    ("Moved from Kerala to Karnataka", None),  # two states: don't guess
    ("I'm 45", None),
])
def test_state_from_the_message_when_the_model_skips_it(text, state):
    ex = gate(form(), text, Household(), set())
    assert ex.shared.get("state") == state


def test_implied_state_does_not_overwrite_a_known_one():
    hh = Household()
    hh.update_shared({"state": "Kerala"})
    assert "state" not in gate(form(), "my son studies in Chennai", hh, set()).shared


SCREENSHOT_3 = ("I'm Arjun, 19, in first year of B.E. I studied Class 6 to 12 in a government school and was in the top 80 "
                "percentile in Class 12. We're SC, family income ₹2.2 lakh. I have a bank account.")


def test_misplaced_fields_are_moved_not_dropped():
    raw = form(household={"category": "sc", "has_bank_account": True},
               members=[{"name": "Arjun", "relation": "self", "age": 19, "annual_family_income": 220000,
                         "education_level": "undergraduate"}])
    ex = gate(raw, SCREENSHOT_3, Household(), set())
    assert ex.shared == {"category": "sc", "annual_family_income": 220000}
    assert ex.members[0]["has_bank_account"] is True and not ex.dropped


def test_income_the_model_skipped_is_read_from_the_text():
    raw = form(household={"category": "sc"}, members=[{"name": "Arjun", "relation": "self", "age": 19}])
    assert gate(raw, SCREENSHOT_3, Household(), set()).shared["annual_family_income"] == 220000
    # an amount that isn't income-like stays unsaved
    assert "annual_family_income" not in gate(form(), "Mudra gives loans up to 10,00,000", Household(), set()).shared


def test_personal_field_goes_to_the_only_known_member():
    hh = Household()
    hh.upsert_member("Kamala", "self", {"age": 81})
    ex = gate(form(household={"has_bank_account": True}), "yes, I have a bank account", hh, set())
    assert ex.members == [{"name": "Kamala", "relation": None, "has_bank_account": True}]


@pytest.mark.parametrize("text,value", [
    (SCREENSHOT_3, True),
    ("I'm Meena, 41. I don't have a bank account.", False),
    ("I'm Meena, 41. I have no bank account.", False),
    ("I'm Meena, 41. My husband has a bank account.", None),  # not the user's own: leave it to the model
])
def test_first_person_bank_account(text, value):
    ex = gate(form(members=[{"name": "self", "relation": "self", "age": 41 if "41" in text else 19}]), text, Household(), set())
    assert ex.members[0].get("has_bank_account") is value


KAMALA_TEXT = ("I'm Kamala, 81, a widow living alone in a village near Salem. My income is about ₹60,000 a year. "
               "I have a BPL card, a pucca house, gas connection and a bank account.")


def test_skipped_yes_no_facts_are_read_from_the_text():
    # what qwen3:4b actually returned for Kamala: no ration card, house or gas
    raw = form(household={"state": "Tamil Nadu", "residence": "rural", "annual_family_income": 60000},
               members=[{"name": "Kamala", "relation": "self", "age": 81, "gender": "female", "has_bank_account": True}])
    ex = gate(raw, KAMALA_TEXT, Household(), set())
    assert ex.shared["is_bpl"] is True and ex.shared["owns_pucca_house"] is True and ex.shared["has_lpg_connection"] is True


def test_the_models_reading_wins_over_the_rules():
    ex = gate(form(household={"owns_pucca_house": False}), "We live in our own pucca house", Household(), set())
    assert ex.shared["owns_pucca_house"] is False


@pytest.mark.parametrize("text,expected", [
    ("Nobody in the family pays income tax.", {"is_income_tax_payer": False}),
    ("My husband pays income tax.", {"is_income_tax_payer": True}),
    ("We don't have a BPL card.", {"is_bpl": False}),
    ("We have an Antyodaya card", {"is_bpl": True}),
    ("We have no LPG connection and cook on firewood.", {"has_lpg_connection": False}),
    ("We have gas but no farmland.", {"has_lpg_connection": True, "owns_agricultural_land": False}),
    ("We farm our own land, 2 acres.", {"owns_agricultural_land": True}),
    ("We own a house and a car.", {"owns_pucca_house": True, "owns_four_wheeler": True}),
    ("We don't own a car.", {"owns_four_wheeler": False}),
    ("We live in a rented house.", {"owns_pucca_house": False}),
    ("I'm Arjun, 19, studying B.E.", {}),
])
def test_household_flags(text, expected):
    assert household_flags(text) == expected


def test_off_topic_messages_set_no_flags():
    assert gate(form(off_topic=True), "Is gas cheaper this month?", Household(), set()).shared == {}


FAMILY = ("We live in a village near Madurai. My husband Murugan (58) farms our own land, I'm Selvi (52), our daughter "
          "Kavya (19) is in B.Sc. after studying in a government school, and my mother-in-law is 74. Family income is "
          "about 1.1 lakh a year.")


def test_one_persons_age_cannot_land_on_another():
    raw = form(members=[{"name": "Murugan", "relation": "husband", "age": 58},
                        {"name": "mother-in-law", "relation": "mother-in-law", "age": 58},  # the bug seen live
                        {"name": "Selvi", "relation": "self", "age": 52},
                        {"name": "Kavya", "relation": "daughter", "age": 19}])
    ex = gate(raw, FAMILY, Household(), set())
    ages = {m["name"]: m.get("age") for m in ex.members}
    assert ages == {"Murugan": 58, "mother-in-law": None, "Selvi": 52, "Kavya": 19}
    good = gate(form(members=[{"name": "mother-in-law", "relation": "mother-in-law", "age": 74}]), FAMILY, Household(), set())
    assert good.members[0]["age"] == 74


@pytest.mark.parametrize("text,name,relation,age,ok", [
    ("I'm 34", "self", "self", 34, True),
    ("I am Lakshmi and I am 34 years old. My son is 7.", "Lakshmi", "self", 34, True),
    ("I am Lakshmi and I am 34 years old. My son is 7.", "son", "son", 34, False),
    ("our 72-year-old father lives with us, I'm 40", "father", "father", 72, True),
    ("Sorry, Kamala is actually 75", "Kamala", None, 75, True),
])
def test_age_near_person(text, name, relation, age, ok):
    from yojana_mitra.extraction import age_near_person
    assert age_near_person(age, text, name, relation, n_people=3) is ok
