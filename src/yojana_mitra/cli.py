"""Command line: ingest, chat, plan, eval, doctor."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

MAX_PLAN_FILE_BYTES = 100_000


def _ingest(args: argparse.Namespace) -> int:
    from .corpus import load_corpus
    from .factory import build_store

    docs = load_corpus(Path(args.corpus) if args.corpus else None)
    report = build_store().ingest(docs, rebuild=args.rebuild)
    print(f"Indexed {len(docs)} schemes: {report.added} added, {report.updated} updated, "
          f"{report.unchanged} unchanged, {report.deleted} removed ({report.total} chunks).")
    return 0


def _chat(_: argparse.Namespace) -> int:
    from .agent import AgentError
    from .config import get_settings
    from .factory import build_agent
    from .security import InputError, sanitize_user_message

    agent = build_agent()
    session = agent.new_session()
    limit = get_settings().max_user_chars
    print("Yojana Mitra. Tell me about your family (where you live, each person's age, income...). "
          "Type 'exit' to quit, 'reset' to start over.\n")
    while True:
        try:
            raw = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if raw.strip().lower() in {"exit", "quit"}:
            return 0
        if raw.strip().lower() == "reset":
            session = agent.new_session()
            print("  … cleared\n")
            continue
        streamed: list[str] = []

        def show(piece: str) -> None:
            if not streamed:
                print("\nmitra> ", end="")
            streamed.append(piece)
            print(piece, end="", flush=True)

        try:
            reply = agent.respond(session, sanitize_user_message(raw, limit), on_event=lambda m: print(f"  … {m}"),
                                  on_token=show)
        except (InputError, AgentError) as exc:
            print(f"! {exc}")
            continue
        if streamed and not reply.used_template:
            print("\n")
        else:  # nothing streamed, or the streamed draft was replaced by the checked template
            if streamed:
                print("\n  (replaced by the checked version below)")
            print(f"\nmitra> {reply.text}\n")
        if reply.saved:
            print("  Noted: " + "; ".join(reply.saved))
        for w in reply.warnings:
            print(f"  ⚠ {w}")
        if reply.plan is not None:
            t = reply.plan.totals
            print(f"  Plan: ₹{t['annual_cash_inr_total']:,}/year cash, {len(reply.plan.items)} schemes, "
                  f"{len(reply.plan.roadmap)} roadmap steps (run 'yojana-mitra plan' for the full printable plan)")
        for cid, hit in reply.sources:
            print(f"  [{cid}] {hit.scheme_name}: {hit.section} ({hit.source_url})")
        print()


def _plan(args: argparse.Namespace) -> int:
    """Deterministic household plan from a JSON file: no LLM, no Ollama needed."""
    import json

    from .corpus import load_corpus
    from .evaluation import household_from_dict
    from .planner import HouseholdPlanner
    from .roadmap import render_plan_markdown
    from .rules import load_rulebook

    path = Path(args.file)
    if path.stat().st_size > MAX_PLAN_FILE_BYTES:
        raise ValueError("household file is too large")
    plan = HouseholdPlanner(load_rulebook(), load_corpus()).plan(household_from_dict(json.loads(path.read_text("utf-8"))))
    md = render_plan_markdown(plan)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Plan written to {args.out}")
    else:
        print(md)
    return 0


def _eval(args: argparse.Namespace) -> int:
    from .corpus import load_corpus
    from .evaluation import run_eligibility_eval, run_household_eval, run_retrieval_eval
    from .factory import build_store
    from .planner import HouseholdPlanner
    from .rules import load_rulebook

    el = run_eligibility_eval(load_rulebook())
    print(f"Eligibility engine: {el.correct}/{el.checks} correct ({el.accuracy:.0%})")
    for f in el.failures:
        print(f"  FAIL {f}")
    hh = run_household_eval(HouseholdPlanner(load_rulebook(), load_corpus()))
    print(f"Household planner: {hh.correct}/{hh.checks} checks correct over {hh.cases} households ({hh.accuracy:.0%})")
    for f in hh.failures:
        print(f"  FAIL {f}")
    if not args.skip_retrieval:
        m = run_retrieval_eval(build_store(), k=args.k)
        print(f"Retrieval ({m.n} questions): hit@1 {m.hit_at_1:.0%}, hit@{m.k} {m.hit_at_k:.0%}, MRR {m.mrr:.2f}")
        for q in m.misses:
            print(f"  MISS {q}")
    return 0 if not (el.failures or hh.failures) else 1


def _doctor(_: argparse.Namespace) -> int:
    from .factory import doctor

    ok_all = True
    for name, ok, detail in doctor():
        ok_all &= ok
        print(f"[{'ok' if ok else '!!'}] {name}" + (f": {detail}" if detail else ""))
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="yojana-mitra", description="Government scheme eligibility agent (local RAG).")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest", help="index scheme documents into ChromaDB")
    pi.add_argument("--rebuild", action="store_true", help="drop and rebuild the index")
    pi.add_argument("--corpus", help="folder of scheme .md files (default: bundled corpus)")
    pi.set_defaults(fn=_ingest)
    sub.add_parser("chat", help="chat in the terminal").set_defaults(fn=_chat)
    pp = sub.add_parser("plan", help="print a household benefit plan from a JSON file (no LLM needed)")
    pp.add_argument("file", help="household JSON: {\"household\": {...}, \"members\": [{\"name\": ...}, ...]}")
    pp.add_argument("--out", help="write the plan to this Markdown file")
    pp.set_defaults(fn=_plan)
    pe = sub.add_parser("eval", help="evaluate the rule engine and retrieval")
    pe.add_argument("--k", type=int, default=5)
    pe.add_argument("--skip-retrieval", action="store_true")
    pe.set_defaults(fn=_eval)
    sub.add_parser("doctor", help="check Ollama, models and index").set_defaults(fn=_doctor)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as exc:
        logging.getLogger(__name__).debug("command failed", exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
