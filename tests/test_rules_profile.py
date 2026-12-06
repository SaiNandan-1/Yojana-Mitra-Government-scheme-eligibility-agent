import pytest

from yojana_mitra.evaluation import run_eligibility_eval
from yojana_mitra.profile import FIELD_NAMES, FIELD_QUESTIONS, HOUSEHOLD_FIELDS, MEMBER_FIELDS, Household, Profile, member_key
from yojana_mitra.rules import RuleBook, RuleError, Tri, evaluate


# ---- profile ------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [("maharashtra", "Maharashtra"), ("  Tamil   Nadu ", "Tamil Nadu"),
                                          ("Orissa", "Odisha"), ("TN", "Tamil Nadu"), ("tamilnadu", "Tamil Nadu")])
def test_state_normalisation(raw, expected):
    assert Profile(state=raw).state == expected


def test_unknown_state_rejected():
    with pytest.raises(ValueError):
        Profile(state="Atlantis")


def test_household_updates_isolate_bad_fields():
    hh = Household()
    errs = hh.update_shared({"state": "Narnia", "annual_family_income": 120000, "age": 30, "income": 5})
    assert hh.shared == {"annual_family_income": 120000}
    # "income" is an alias of annual_family_income; the real field name wins, so it is not an error.
    assert set(errs) == {"state", "age"} and "not a household field" in errs["age"]
    key, errs = hh.upsert_member("Selvi Amma", "mother", {"age": 300, "gender": "female", "state": "Tamil Nadu", "is_family_head": "yes"})
    assert key == "selvi_amma" and hh.members[key].facts == {"gender": "female", "is_family_head": True}
    assert set(errs) == {"age", "state"}


def test_member_limit_and_keys():
    hh = Household()
    for i in range(12):
        hh.upsert_member(f"Person {i}", None, {})
    with pytest.raises(ValueError, match="at most"):
        hh.upsert_member("One more", None, {})
    with pytest.raises(ValueError):
        member_key("!!!")
    assert hh.remove_member("person 3") and not hh.remove_member("nobody")


def test_profile_merges_shared_member_and_derived_facts():
    hh = Household()
    hh.update_shared({"state": "Tamil Nadu", "annual_family_income": 300000})
    hh.upsert_member("Ravi", "self", {"age": 40, "govt_employee_self": True})
    hh.upsert_member("Meena", "daughter", {"age": 12, "disability_percent": 45})
    p = hh.profile_for("meena")
    assert p.state == "Tamil Nadu" and p.age == 12
    assert p.family_has_disabled_member is True and p.govt_employee_in_family is True


def test_field_partition_is_complete():
    assert set(HOUSEHOLD_FIELDS) | set(MEMBER_FIELDS) | {"family_has_disabled_member"} == set(FIELD_NAMES)
    assert not set(HOUSEHOLD_FIELDS) & set(MEMBER_FIELDS)


def test_every_field_has_a_question():
    assert set(FIELD_QUESTIONS) == set(FIELD_NAMES)


# ---- three-valued logic ----------------------------------------------------------------
LEAF_A = {"field": "age", "op": "gte", "value": 18, "reason": "adult"}
LEAF_B = {"field": "is_bpl", "op": "is_true", "reason": "bpl"}


@pytest.mark.parametrize(
    "node,profile,expected",
    [
        ({"all": [LEAF_A, LEAF_B]}, {"age": 20, "is_bpl": True}, Tri.TRUE),
        ({"all": [LEAF_A, LEAF_B]}, {"age": 20}, Tri.UNKNOWN),
        ({"all": [LEAF_A, LEAF_B]}, {"age": 10}, Tri.FALSE),  # FALSE dominates UNKNOWN in AND
        ({"any": [LEAF_A, LEAF_B]}, {"is_bpl": True}, Tri.TRUE),  # TRUE dominates UNKNOWN in OR
        ({"any": [LEAF_A, LEAF_B]}, {"age": 10}, Tri.UNKNOWN),
        ({"any": [LEAF_A, LEAF_B]}, {"age": 10, "is_bpl": False}, Tri.FALSE),
        ({"not": LEAF_B}, {"is_bpl": False}, Tri.TRUE),
        ({"not": LEAF_B}, {}, Tri.UNKNOWN),
    ],
)
def test_kleene_logic(node, profile, expected):
    assert evaluate(node, profile).value is expected


def test_missing_fields_reported_once():
    rb = RuleBook.from_json({"x": {"rule": {"all": [LEAF_A, {"field": "age", "op": "lte", "value": 40}, LEAF_B]}}})
    res = rb.check("x", Profile(), who="Kavya")
    assert res.status == "needs_info"
    assert res.missing_fields == ("age", "is_bpl")
    assert res.questions[0] == "How old is Kavya?" and "ration card" in res.questions[1]


def test_verify_flag_gives_likely_eligible():
    rb = RuleBook.from_json({"x": {"verify": True, "rule": LEAF_A}, "y": {"rule": LEAF_A}})
    assert rb.check("x", Profile(age=30)).status == "likely_eligible"
    assert rb.check("y", Profile(age=30)).status == "eligible"


@pytest.mark.parametrize(
    "bad",
    [
        {"x": {"rule": {"field": "salary", "op": "gte", "value": 1}}},
        {"x": {"rule": {"field": "age", "op": "between", "value": 1}}},
        {"x": {"rule": {"field": "age", "op": "gte"}}},
        {"x": {"rule": {"all": []}}},
        {"x": {"rule": {"all": [LEAF_A], "any": [LEAF_B]}}},
        {"x": {"rule": LEAF_A, "extra": 1}},
    ],
)
def test_malformed_rules_rejected(bad):
    with pytest.raises(RuleError):
        RuleBook.from_json(bad)


def test_rules_match_corpus(rulebook, docs):
    assert set(rulebook.rules) == {d.meta.id for d in docs}


def test_eligibility_eval_cases_all_pass(rulebook):
    m = run_eligibility_eval(rulebook)
    assert m.checks >= 50
    assert m.failures == []
