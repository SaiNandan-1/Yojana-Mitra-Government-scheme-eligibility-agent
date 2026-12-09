# Yojana Mitra: Family Scheme Planner for Tamil Nadu

An AI agent (Ollama + ChromaDB RAG) that finds the government schemes a whole family can get and gives a step-by-step plan to apply.

**Author:** Aranala Sai Nandan (PRN 230200003) 





Requirements

* Python 3.10 or newer
* [Ollama](https://ollama.com/download)
* About 4 GB of free disk space for the models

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
.venv\\Scripts\\activate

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
streamlit run app.py --server.address 127.0.0.1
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
yojana-mitra plan examples/salem\_grandmother.json
```

## Configuration (environment variables)

Settings are read from `.env` (copied from `.env.example`). No API key is needed to run locally.

|Variable|Default|Purpose|
|-|-|-|
|`OLLAMA\_HOST`|`http://127.0.0.1:11434`|Where Ollama runs|
|`CHAT\_MODEL`|`qwen3:4b`|Chat model|
|`EMBED\_MODEL`|`bge-m3`|Embedding model for search|
|`NUM\_CTX`|`4096`|Model context size (fits a 4 GB GPU)|
|`FAST\_REPLIES`|`0`|`1` = one model call per message (faster)|
|`OLLAMA\_API\_KEY`|*(empty)*|Only for Ollama Cloud. Never commit it|
|`ALLOW\_REMOTE\_OLLAMA`|`0`|Must be `1` to use a non-local host such as Ollama Cloud|
|`STRUCTURED\_OUTPUT`|`1`|Set `0` for Ollama Cloud (no JSON-schema mode)|
|`EMBED\_BACKEND`|`ollama`|`hashing` = built-in offline embeddings (no embedding model needed)|
|`AUTO\_INGEST`|`0`|`1` = build the search index on first start|

## Deploying (Streamlit Community Cloud + Ollama Cloud)

1. Create an API key at https://ollama.com/settings/keys (sign in first).
2. Go to https://share.streamlit.io, choose **Create app → Deploy a public app from GitHub**, pick this repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste the contents of `.streamlit/secrets.toml.example` into **Secrets**, replacing the key placeholder with your key.
4. Click **Deploy**. The first start builds the search index (about a minute).

The hosted demo uses Ollama Cloud's `gemma4:31b` for the model and the built-in offline embeddings for search; the local setup above uses `qwen3:4b` and `bge-m3` on your own computer.

## Tests

```bash
python -m pip install -e ".\[dev]"
pytest
yojana-mitra eval
```

## Stopping

Press **Ctrl+C** in the terminal running the app, then run `ollama stop qwen3:4b` and `deactivate`.

## Troubleshooting

* **"Cannot reach Ollama"**: start the Ollama app, or run `ollama serve`.
* **Slow replies**: run `ollama ps` while the app is answering; the PROCESSOR column should be mostly GPU. Close other heavy apps, or set `FAST\_REPLIES=1` in `.env` and restart the app.
* **"The scheme index is empty"**: run `yojana-mitra ingest`.

