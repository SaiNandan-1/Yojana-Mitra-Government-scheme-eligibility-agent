# 🏛️ Yojana Mitra: Family Scheme Planner for Tamil Nadu

A local AI agent that interviews a family and finds **every government scheme the whole household can get**: 18 central schemes plus 5 Tamil Nadu schemes. It totals the value, shows what would unlock more, and produces a **step-by-step application roadmap**. It uses **RAG over ChromaDB** and **Ollama**, runs entirely on your machine, and is built to work well with a small model (**qwen3:4b** on a 4 GB GPU such as a GTX 1650).

What sets it apart from a scheme chatbot:

| Feature | What it does |
|---|---|
| Household planner | Evaluates every member against every scheme. Applies one-per-family rules (e.g. CMCHIS and PM-KISAN go to one member), resolves conflicts (CSSS can't be combined with another scholarship), and totals recurring cash, one-time grants, health cover and credit. |
| Near-miss analysis | Finds what would unlock more: actions ("open a Jan Dhan account for Selvi → PMSBY") and milestones ("Arun, after joining college → Tamizh Pudhalvan"; "Murugan at 60, in 2 years → old-age pension"). |
| Application roadmap | Orders the work: bank accounts first, documents in dependency order (Aadhaar → ration card → e-Sevai certificates), then applications grouped by office to minimise trips. Downloadable as a checklist. |
| Question ranking | Asks next about the fact that would settle the most still-undecided schemes, and skips questions that don't fit (no "are you studying?" for an 81-year-old). |
| Enrolment status | Shows schemes that are eligible but closed to new applicants (e.g. Magalir Urimai Thogai, as of Nov 2026) separately, and leaves them out of the totals. |

## How the agent works

Small models are unreliable at multi-step tool calling: they print calls as text, invent field names and loop. So every message goes through a **fixed three-step pipeline** with at most two model calls:

1. **Understand.** One model call fills in a JSON form with the facts and any scheme question in the message. Ollama's *structured outputs* constrain the model to the form's schema, so the JSON is always valid. Then an **evidence gate** keeps only facts the user's words support (keywords for each field, ages as written numbers, people named in the message, or a direct answer to the question asked last turn), and amounts are re-read from the text by a deterministic parser.
2. **Decide (no model).** The household is updated through field validation, the rule engine and planner rebuild the plan, and if the user asked something, ChromaDB retrieves guideline passages.
3. **Explain.** One streamed model call writes a short reply from a fact sheet. A **grounding check** compares every figure and citation with the facts. If anything doesn't match, the reply is replaced by a template written from the same facts. `FAST_REPLIES=1` always uses the template (one model call per message).

The model never decides eligibility and never sees more than one message plus the fact sheet, so prompts stay small and fast.

## Quick start

```bash
ollama pull qwen3:4b      # chat model
ollama pull bge-m3        # multilingual embeddings for search
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env      # Windows: copy .env.example .env
yojana-mitra ingest       # build the ChromaDB index
yojana-mitra doctor       # check the setup
streamlit run app.py      # chat UI; or: yojana-mitra chat
```

You can try the planner without any model: `yojana-mitra plan examples/tn_farming_family.json`

### Settings for a 4 GB GPU

The defaults in `.env.example` are tuned for qwen3:4b on a GTX 1650: `NUM_CTX=4096` (fits in video memory) and `EMBED_ON_CPU=1` (keeps the search model off the GPU). Check with `ollama ps` while the app answers: PROCESSOR should be mostly GPU. If replies are still slow, set `FAST_REPLIES=1`.

## Commands

| Command | What it does |
|---|---|
| `yojana-mitra ingest [--rebuild]` | Chunk, embed and index the scheme documents (incremental) |
| `yojana-mitra chat` | Terminal chat (`reset` starts over) |
| `yojana-mitra plan FILE.json [--out plan.md]` | Deterministic household plan from a JSON file, no LLM needed |
| `yojana-mitra eval` | Eligibility-engine accuracy, household-planner checks, retrieval hit@k / MRR |
| `yojana-mitra doctor` | Checks that Ollama is running, the models are pulled and the index exists |

## Tests and evaluation

```bash
pip install -e ".[dev]"
pytest                          # 161 tests, no Ollama needed
yojana-mitra eval               # 54/54 eligibility checks, 70/70 household checks
bandit -r src app.py            # 0 issues
```

`examples/` holds 8 test families (Chennai auto driver, Salem grandmother, SC engineering student, Thanjavur potters, Coimbatore IT couple, tailoring entrepreneur, Kerala couple, Madurai farmers).

**ChromaDB advisories.** pip-audit reports 2026 advisories for chromadb 1.5.9 that affect Chroma running as a network server. This project only uses the embedded client (no server, no auth provider, no server-side embedding function), so they don't apply. Upgrade when a fixed release ships.

## Disclaimer

Scheme rules change. The corpus was verified on 2026-12-04, and every document lists its source and verification date. The app gives guidance, not an official decision.
