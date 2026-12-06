"""Headless UI tests with Streamlit's AppTest; the agent is backed by the scripted fake model."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import form
from yojana_mitra import factory
from yojana_mitra.agent import AgentError

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def _fresh_cache():
    st.cache_resource.clear()  # the app caches its agent; each test installs its own
    yield
    st.cache_resource.clear()


@pytest.fixture
def scripted_app(monkeypatch, make_agent):
    def _install(forms, replies=()):
        agent, _ = make_agent(forms, replies)
        monkeypatch.setattr(factory, "build_agent", lambda *a, **k: agent)
        return AppTest.from_file(APP, default_timeout=60)

    return _install


def test_app_starts(scripted_app):
    at = scripted_app([]).run()
    assert not at.exception
    assert "Yojana Mitra" in at.title[0].value


def test_chat_round_trip_updates_sidebar(scripted_app):
    msg = "Tamil Nadu, income 1 lakh. My mother-in-law Paati is 74, I'm Selvi, 45, no bank account"
    forms = [form(household={"state": "Tamil Nadu", "annual_family_income": 100000},
                  members=[{"name": "Paati", "relation": "mother-in-law", "age": 74, "gender": "female"},
                           {"name": "Selvi", "relation": "self", "age": 45, "gender": "female", "has_bank_account": False}])]
    at = scripted_app(forms, ["Paati can enrol in the **elderly health scheme**. Open a bank account for Selvi first."])
    at.run()
    at.chat_input[0].set_value(msg).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "elderly health scheme" in text
    assert any("Noted:" in c.value and "Paati age: 74" in c.value for c in at.caption)
    assert "Your household benefit plan" in " ".join(h.value for h in at.subheader)
    assert any("Step 1: Open bank accounts first" in e.label for e in at.expander)
    assert any("Paati" in m.value for m in at.sidebar.markdown)


def test_off_topic_message(scripted_app):
    at = scripted_app([form(off_topic=True)]).run()
    at.chat_input[0].set_value("Who won the cricket match?").run()
    assert not at.exception
    assert any("only help with government schemes" in m.value for m in at.markdown)


def test_setup_error_is_friendly(monkeypatch):
    def broken(*a, **k):
        raise AgentError("The scheme index is empty. Run: yojana-mitra ingest")

    monkeypatch.setattr(factory, "build_agent", broken)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "yojana-mitra ingest" in at.error[0].value
