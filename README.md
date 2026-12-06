# Yojana Mitra: Family Scheme Planner for Tamil Nadu

A local AI agent (Ollama + ChromaDB RAG) that finds the government schemes a whole family can get and gives a step-by-step plan to apply.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/download)
- About 4 GB of free disk space for the models

## Setup

Run these in a terminal from the project folder (the one containing `requirements.txt`).

**1. Download the models** (Ollama must be running):

```bash
ollama pull qwen3:4b
ollama pull bge-m3
```

**2. Create and activate a virtual environment:**

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install the project:**

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

**4. Create the settings file:**

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

**5. Build the scheme search index:**

```bash
yojana-mitra ingest
```

**6. Check the setup** (every line should say OK):

```bash
yojana-mitra doctor
```

## Run

**Web app:**

```bash
streamlit run app.py
```

Then open http://127.0.0.1:8501 and describe your family, for example:

> We live in a village near Salem, Tamil Nadu. I'm Kamala, 81, female. Our income is ₹60,000 a year. We have a BPL ration card, a pucca house and a gas connection. I have a bank account. Nobody in the family pays income tax or has a government job.

Use **Clear my data and start over** in the sidebar before describing a different family.

**Terminal chat:**

```bash
yojana-mitra chat
```

**Plan from a file (no model needed):**

```bash
yojana-mitra plan examples/salem_grandmother.json
```

## Tests

```bash
python -m pip install -e ".[dev]"
pytest
yojana-mitra eval
```

## Stopping

Press **Ctrl+C** in the terminal running the app, then run `ollama stop qwen3:4b` and `deactivate`.

## Troubleshooting

- **"Cannot reach Ollama"**: start the Ollama app, or run `ollama serve`.
- **Slow replies**: run `ollama ps` while the app is answering; the PROCESSOR column should be mostly GPU. Close other heavy apps, or set `FAST_REPLIES=1` in `.env` and restart the app.
- **"The scheme index is empty"**: run `yojana-mitra ingest`.
