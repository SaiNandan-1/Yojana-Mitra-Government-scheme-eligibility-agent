import json

import pytest

from yojana_mitra.evaluation import household_from_dict, load_eval, run_household_eval
from yojana_mitra.grounding import numbers_in
from yojana_mitra.planner import HouseholdPlanner
from yojana_mitra.profile import Household
from yojana_mitra.roadmap import inr, load_catalog, ordered_documents, render_plan_markdown


@pytest.fixture(scope="module")
def planner(rulebook, docs):
    return HouseholdPlanner(rulebook, docs)


@pytest.fixture(scope="module")
def farm_plan(planner):
    return planner.plan(household_from_dict(load_eval("household_cases.json")[0]))


def _hh(shared, *members):
    hh = Household()
    assert hh.update_shared(shared) == {}
    for m in members:
        m = dict(m)
        _, errs = hh.upsert_member(m.pop("name"), m.pop("relation", None), m)
        assert errs == {}
    return hh


# ---- evaluation set -------------------------------------------------------------------
def test_household_eval_cases_all_pass(planner):
    m = run_household_eval(planner)
    assert m.cases == 10 and m.checks >= 60
    assert m.failures == []


# ---- selection ------------------------------------------------------------------------
def test_household_scheme_goes_to_one_member_preferring_family_head(planner):
    hh = _hh({"state": "Tamil Nadu", "annual_family_income": 100000},
             {"name": "Amma", "age": 60, "gender": "female"},
             {"name": "Selvi", "age": 40, "gender": "female", "is_family_head": True})
    items = [i for i in planner.plan(hh).items if i.scheme_id == "tn_cmchis"]
    assert len(items) == 1 and items[0].member_key == "selvi"
    assert items[0].beneficiary == "Household (through Selvi)"


def test_household_scheme_falls_back_to_eldest(planner):
    hh = _hh({"state": "Tamil Nadu", "annual_family_income": 100000},
             {"name": "A", "age": 30}, {"name": "B", "age": 66})
    assert [i.member_key for i in planner.plan(hh).items if i.scheme_id == "tn_cmchis"] == ["b"]


def test_person_scheme_goes_to_every_eligible_member(planner):
    hh = _hh({"state": "Tamil Nadu"},
             {"name": "Twin1", "age": 25, "has_bank_account": True},
             {"name": "Twin2", "age": 25, "has_bank_account": True})
    assert sorted(i.member_key for i in planner.plan(hh).items if i.scheme_id == "pmsby") == ["twin1", "twin2"]


def test_benefit_variants_apply(planner):
    hh = _hh({"state": "Bihar", "is_bpl": True}, {"name": "Dadi", "age": 82})
    item = next(i for i in planner.plan(hh).items if i.scheme_id == "ignoaps")
    assert item.annual_inr == 6000  # ₹500/month at 80+


def test_closed_enrolment_excluded_from_totals(farm_plan):
    assert [i.scheme_id for i in farm_plan.closed] == ["tn_magalir_urimai"]
    assert all(i.scheme_id != "tn_magalir_urimai" for i in farm_plan.items)
    assert farm_plan.totals["annual_cash_inr_total"] == 32400


def test_totals_split_confirmed_and_likely(farm_plan):
    t = farm_plan.totals
    assert t["annual_cash_inr_confirmed"] + t["annual_cash_inr_likely"] == t["annual_cash_inr_total"]
    assert t["one_time_inr"] == 120000  # PMAY-G
    assert {c["scheme"] for c in t["health_and_insurance_cover"]} >= {
        "Ayushman Vay Vandana (PM-JAY for all aged 70+)",
        "Chief Minister's Comprehensive Health Insurance Scheme (CMCHIS, Tamil Nadu)"}


def test_other_state_gets_no_tn_schemes(planner):
    hh = _hh({"state": "Kerala", "annual_family_income": 50000}, {"name": "Appooppan", "age": 75})
    plan = planner.plan(hh)
    assert not any(i.scheme_id.startswith("tn_") for i in plan.items + plan.closed)
    assert any(i.scheme_id == "pmjay_vay_vandana" for i in plan.items)


# ---- near-miss -------------------------------------------------------------------------
def test_unlocks(farm_plan):
    by = {(u.member_key, u.key): u for u in farm_plan.unlocks}
    assert by[("selvi", "open_bank_account")].scheme_ids == ["pmsby"]
    assert by[("arun", "join_higher_education")].scheme_ids == ["tn_tamizh_pudhalvan"]
    assert by[("murugan", "age_60")].text == "At age 60 (in 2 years)"
    assert [u.kind for u in farm_plan.unlocks] == sorted((u.kind for u in farm_plan.unlocks),
                                                          key={"action": 0, "milestone": 1, "age": 2}.get)


def test_no_unlock_for_household_scheme_already_taken(planner):
    hh = _hh({"state": "Tamil Nadu", "annual_family_income": 100000},
             {"name": "A", "age": 40, "has_bank_account": False}, {"name": "B", "age": 45, "has_bank_account": True})
    plan = planner.plan(hh)
    assert all("tn_cmchis" not in u.scheme_ids for u in plan.unlocks)


def test_age_milestone_respects_horizon(planner):
    hh = _hh({"state": "Odisha", "is_bpl": True}, {"name": "X", "age": 50})
    assert not any(u.key.startswith("age_") for u in planner.plan(hh).unlocks)  # 60 is 10 years away


# ---- questions -------------------------------------------------------------------------
def test_questions_ranked_and_merged(planner):
    hh = _hh({"state": "Tamil Nadu"}, {"name": "Ravi", "age": 30}, {"name": "Anu", "age": 28})
    qs = planner.plan(hh).questions
    assert qs[0].startswith("What is the family's total annual income")
    assert any(q.startswith("For Ravi and Anu:") for q in qs)
    assert len(qs) == len(set(qs)) <= 5


def test_first_question_without_members(planner):
    assert "Who is in your family" in planner.plan(Household(shared={"state": "Tamil Nadu"})).questions[0]


# ---- roadmap -------------------------------------------------------------------------
def test_roadmap_order(farm_plan):
    titles = [s.title for s in farm_plan.roadmap]
    assert titles[0] == "Open bank accounts first"
    assert titles.index("Collect the documents you'll need") < titles.index("Get certificates in one e-Sevai visit")
    assert [s.number for s in farm_plan.roadmap] == list(range(1, len(titles) + 1))
    first_apply = next(i for i, t in enumerate(titles) if t.startswith("Apply at"))
    assert titles[first_apply] == "Apply at: Your bank branch"


def test_jan_dhan_not_duplicated(farm_plan):
    tasks = [t for s in farm_plan.roadmap for t in s.tasks]
    assert sum("Jan Dhan" in t and "Selvi" in t for t in tasks) == 1


def test_document_dependency_order():
    order = ordered_documents({"income_certificate", "community_certificate"})
    assert order.index("aadhaar") < order.index("ration_card") < order.index("income_certificate")


def test_markdown_plan_is_complete(farm_plan):
    md = render_plan_markdown(farm_plan)
    assert "₹32,400 a year" in md and "₹1,20,000" in md
    assert "- [ ] Open a zero-balance PM Jan Dhan account for Selvi" in md
    assert "Eligible but not open for new applications" in md and "How to unlock more" in md


def test_plan_json_is_serialisable(farm_plan):
    d = json.loads(json.dumps(farm_plan.to_dict(), ensure_ascii=False))
    assert d["totals"]["annual_cash_inr_total"] == 32400 and d["roadmap"][0]["title"]


@pytest.mark.parametrize("n,expected", [(0, "₹0"), (999, "₹999"), (6000, "₹6,000"), (120000, "₹1,20,000"),
                                        (10000000, "₹1,00,00,000")])
def test_indian_number_format(n, expected):
    assert inr(n) == expected


# ---- metadata consistency ----------------------------------------------------------
def test_scheme_metadata_is_consistent(docs):
    cat = load_catalog()
    for d in docs:
        m = d.meta
        assert m.apply_via in cat["channels"], m.id
        assert set(m.documents) <= set(cat["documents"]), m.id
        assert set(m.conflicts_with) <= {x.meta.id for x in docs}, m.id
        if m.enrolment == "closed":
            assert m.enrolment_note, m.id
        # Every structured amount must be stated in the guideline text, so the grounding check can verify it.
        text_numbers = set()
        for _, body in d.sections:
            text_numbers |= numbers_in(body)
        if m.benefit:
            for v in [m.benefit.annual_inr, m.benefit.amount_inr] + [x.annual_inr for x in m.benefit.variants]:
                if v:
                    assert float(v) in text_numbers, f"{m.id}: {v} not stated in the document text"


def test_document_catalogue_has_no_cycles_or_dangling_refs():
    docs = load_catalog()["documents"]
    for d, spec in docs.items():
        assert set(spec["requires"]) <= set(docs), d
    assert set(ordered_documents(set(docs))) == set(docs)


def test_questions_skip_implausible_ones(planner):
    hh = _hh({"state": "Tamil Nadu", "annual_family_income": 60000},
             {"name": "Kamala", "age": 81, "gender": "female"}, {"name": "Divya", "age": 7, "gender": "female"})
    qs = " ".join(planner.plan(hh).questions)
    assert "studying" not in qs and "business" not in qs and "pregnant" not in qs


def test_questions_still_asked_when_plausible(planner):
    hh = _hh({"state": "Tamil Nadu"}, {"name": "Kavya", "age": 19, "gender": "female"})
    assert any("studying" in q for q in planner.plan(hh).questions)


def test_missing_state_is_asked_first(planner):
    hh = _hh({"annual_family_income": 60000}, {"name": "Kamala", "age": 81, "gender": "female"})
    plan = planner.plan(hh)
    assert plan.questions[0].startswith("Which state") and plan.question_fields[0] == "state"
