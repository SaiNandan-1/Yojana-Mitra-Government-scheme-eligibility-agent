"""Streamlit chat UI for Yojana Mitra.  Run:  streamlit run app.py"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud installs requirements.txt but not this package, so make src/ importable.
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _load_streamlit_secrets() -> None:
    """On Streamlit Cloud, settings (and the Ollama API key) live in the app's Secrets, not in .env."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and key.isupper():
                os.environ.setdefault(key, str(value))
    except Exception:  # noqa: BLE001
        log_ = logging.getLogger("yojana_mitra.app")
        log_.debug("no Streamlit secrets file; using environment and .env")  # normal when running locally


_load_streamlit_secrets()

from yojana_mitra.agent import AgentError, AgentReply
from yojana_mitra.config import ConfigError, get_settings
from yojana_mitra.planner import Plan
from yojana_mitra.roadmap import inr, render_plan_markdown
from yojana_mitra.security import InputError, safe_markdown, sanitize_user_message

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("yojana_mitra.app")

st.set_page_config(page_title="Yojana Mitra: Family Scheme Planner", page_icon="🏛️", layout="wide")


@st.cache_resource
def _agent():
    from yojana_mitra.factory import build_agent

    return build_agent()


def _reset() -> None:
    for key in [k for k in st.session_state if k in ("session", "chat") or k.startswith("step_")]:
        st.session_state.pop(key, None)


def _render_reply(reply: AgentReply) -> None:
    st.markdown(safe_markdown(reply.text))
    if reply.saved:
        st.caption("📝 Noted: " + safe_markdown("; ".join(reply.saved)) + ". Wrong? Just tell me the correct detail.")
    for w in reply.warnings:
        st.info(w)
    if reply.sources:
        with st.expander(f"Sources ({len(reply.sources)})"):
            for cid, hit in reply.sources:
                st.markdown(f"**[{cid}] {safe_markdown(hit.scheme_name)}**: {safe_markdown(hit.section)}")
                st.caption(hit.text)
                st.caption(f"Official source: {hit.source_url}")


def _render_plan(plan: Plan) -> None:
    """Everything here comes from the deterministic planner, never from the LLM."""
    t = plan.totals
    st.subheader("📋 Your household benefit plan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cash support / year", inr(t["annual_cash_inr_total"]))
    c2.metric("One-time grants", inr(t["one_time_inr"]))
    c3.metric("Schemes", len(plan.items))
    c4.metric("Steps to apply", len(plan.roadmap))
    if t["annual_cash_inr_likely"]:
        st.caption(f"{inr(t['annual_cash_inr_likely'])} of the yearly cash depends on an official check (likely eligible).")

    st.dataframe(
        [
            {
                "Scheme": i.scheme_name,
                "For": i.beneficiary,
                "Status": "✅ Eligible" if i.status == "eligible" else "🟢 Likely (official check)",
                "Benefit": f"{inr(i.annual_inr)}/year" if i.annual_inr else (i.note or ""),
                "Note": i.conflict_note or "",
            }
            for i in plan.items
        ],
        hide_index=True,
        use_container_width=True,
    )
    if t["health_and_insurance_cover"]:
        with st.expander("🏥 Health and insurance cover"):
            for c in t["health_and_insurance_cover"]:
                st.markdown(f"- **{c['scheme']}**, {c['for']}: up to {inr(c['amount_inr'])}")
    for c in plan.conflicts:
        st.warning(c)
    for i in plan.closed:
        st.info(f"**{i.scheme_name}** ({i.beneficiary}): eligible on paper, but {i.enrolment_note}")
    if plan.unlocks:
        st.markdown("#### 🔓 How to unlock more")
        for u in plan.unlocks:
            st.markdown(f"- **{u.member_name}**: {u.text} → {', '.join(u.scheme_names)}")
    if plan.questions:
        with st.expander("❔ Answer these to check more schemes"):
            for q in plan.questions:
                st.markdown(f"- {q}")
    st.markdown("#### 🗺️ Step-by-step roadmap")
    for s in plan.roadmap:
        with st.expander(f"Step {s.number}: {s.title}", expanded=s.number == 1):
            for j, task in enumerate(s.tasks):
                st.checkbox(task, key=f"step_{s.number}_{j}")
            if s.bring:
                st.caption("Bring: " + ", ".join(s.bring))
            for n in s.notes:
                st.caption(n)
    st.download_button("⬇️ Download the plan", render_plan_markdown(plan).encode("utf-8"),
                       file_name="family_benefit_plan.md", mime="text/markdown")


try:
    settings = get_settings()
    agent = _agent()
except (ConfigError, AgentError) as exc:
    st.error(str(exc))
    st.info("Setup: install Ollama, run `ollama pull qwen3:4b` and `ollama pull bge-m3`, then `yojana-mitra ingest`. "
            "Run `yojana-mitra doctor` to diagnose.")
    st.stop()

if "session" not in st.session_state:
    st.session_state.session = agent.new_session()
    st.session_state.chat = []
session = st.session_state.session

# ---------------------------------------------------------------- sidebar
def _is_local_model() -> bool:
    try:
        s = get_settings()
        return s.llm_provider == "ollama" and s.ollama_host.startswith(
            ("http://127.0.0.1", "http://localhost", "http://[::1]"))
    except ConfigError:
        return True


with st.sidebar:
    st.header("Your family")
    summary = session.household.summary()
    if summary["household"]:
        st.json(summary["household"], expanded=False)
    if summary["members"]:
        for m in summary["members"]:
            facts = ", ".join(f"{k}: {v}" for k, v in m.items() if k not in ("name", "relation") and v is not None)
            st.markdown(f"**{m['name']}**" + (f" ({m['relation']})" if m.get("relation") else ""))
            st.caption(facts or "no details yet")
    else:
        st.caption("Nothing yet. Tell the assistant about your family.")
    st.divider()
    st.button("🗑️ Clear my data and start over", on_click=_reset, use_container_width=True)
    _local = _is_local_model()
    st.caption(
        ("Runs entirely on this computer (Ollama + ChromaDB). " if _local else
         "Hosted demo: your messages are sent to a cloud language model to be read. For real family data, run it "
         "locally. ")
        + "Nothing is saved after you close the page. "
        "This is guidance, not an official decision: confirm on the scheme portal or at an e-Sevai centre."
    )

# ---------------------------------------------------------------- main
st.title("🏛️ Yojana Mitra")
st.caption("Find every government scheme your whole family can get, see the total, and get a step-by-step plan to apply.")

if not st.session_state.chat:
    with st.chat_message("assistant"):
        st.markdown(
            "Vanakkam! Tell me about your family, for example: *\"We live in a village near Madurai. My husband "
            "Murugan (58) farms our own land, I'm Selvi (52), our daughter Kavya (19) is in B.Sc. after studying in a "
            "government school, and my mother-in-law is 74. Family income is about 1.1 lakh a year.\"*"
        )

for role, item in st.session_state.chat:
    with st.chat_message(role):
        if isinstance(item, AgentReply):
            _render_reply(item)
        else:
            st.markdown(safe_markdown(item))

if session.plan is not None:
    _render_plan(session.plan)

prompt = st.chat_input("Type your message…", max_chars=settings.max_user_chars)
if prompt is not None:
    try:
        text = sanitize_user_message(prompt, settings.max_user_chars)
    except InputError as exc:
        st.error(str(exc))
        st.stop()
    st.session_state.chat.append(("user", text))
    with st.chat_message("user"):
        st.markdown(safe_markdown(text))
    try:
        with st.chat_message("assistant"):
            status = st.status("Reading your message…", expanded=False)
            box = st.empty()
            streamed: list[str] = []

            def _on_token(piece: str) -> None:
                streamed.append(piece)
                box.markdown(safe_markdown("".join(streamed)) + " ▌")

            reply = agent.respond(session, text, on_event=lambda m: status.update(label=m), on_token=_on_token)
            status.update(label="Done", state="complete")
        st.session_state.chat.append(("assistant", reply))
    except AgentError as exc:
        st.session_state.chat.pop()
        st.error(str(exc))
        st.stop()
    except Exception:
        st.session_state.chat.pop()
        log.exception("unexpected error")
        st.error("Something went wrong. Please try again.")
        st.stop()
    st.rerun()
