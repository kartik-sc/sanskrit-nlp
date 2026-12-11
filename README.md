# Sanskrit NLP

A reproducible project in Sanskrit natural language processing, in two
phases:

1. **Phase I: corpus analysis.** Build and clean a Sanskrit corpus, then
   measure its vocabulary, frequency laws and sentence structure.
2. **Phase II: Padaccheda.** Neural word segmentation that undoes sandhi and
   splits compounds, with dictionary lookup, served as the **Vākya** web
   app.

**Live:** https://vakya-nu.vercel.app &nbsp;·&nbsp; API:
https://vakya-api.vercel.app/health

**Start here:** [SUMMARY.md](SUMMARY.md) explains Phase II in plain words,
with pipeline diagrams.

![Vākya Reader](docs/img/web_reader.png)

## Phase I: corpus analysis

- Corpus acquisition and preprocessing (AI4Bharat Sangraha)
- Type-token and frequency analysis, Zipf's law
- Vocabulary coverage
- Sentence segmentation, and word and sentence length analysis
- Comparative linguistic experiments

Docs: [preprocessing](docs/PREPROCESSING.md),
[lexical analysis](docs/LEXICAL_ANALYSIS.md),
[methodology](docs/methodology.md),
[segmentation](docs/SEGMENTATION.md),
[observations](docs/observations.md). The report is in [report/](report/).

## Phase II: Padaccheda and Vākya

```
written : कर्मण्येवाधिकारस्ते मा फलेषु कदाचन
split   : कर्मणि एव अधिकारः ते मा फलेषु कदाचन
```

```mermaid
flowchart LR
    DCS["DCS corpus"] --> PAIRS["586,972 training pairs<br/>split by work"]
    P1["Phase I corpus"] --> LM["Character LM"]
    PAIRS --> MODELS["LSTM · LSTM + Phase I · ByT5"]
    LM -->|"initialises"| MODELS
    MODELS --> EVAL["Evaluation on<br/>unseen works"]
    MODELS --> API["FastAPI"]
    LEX["Dictionary<br/>DCS + Monier-Williams"] --> API
    API --> WEB["Vākya web app"]
    EVAL --> WEB
```

- Supervised pairs from the Digital Corpus of Sanskrit, split by whole
  works so that test texts are never seen in training.
- Three splitters, all trained on the same 50,000 pairs:
  - a character LSTM encoder-decoder with attention;
  - the same LSTM initialised from a language model trained on the Phase I
    corpus;
  - a fine-tuned ByT5-small.
- Form → lemma → meaning lookup from DCS and Monier-Williams.
- Related-passage search with FastText vectors trained on the Phase I
  corpus.
- **Vākya**, a Next.js web app with two pages.
  - The Reader splits text, marks restored letters, shows a sandhi diff and
    opens dictionary entries.
  - The Research page presents every result.

| System (5,000 test lines, unseen works) | Member F1 | Exact match |
|---|---:|---:|
| No splitting (identity) | 0.353 | 2.1% |
| LSTM, random start | 0.819 | 46.4% |
| LSTM, Phase I start | 0.845 | 51.1% |
| **ByT5-small** | **0.880** | **53.3%** |

Starting from the Phase I language model raised the LSTM's member F1 in all
three seeds (+1.8 points on average). Full report:
[docs/PADACCHEDA.md](docs/PADACCHEDA.md). Web design and API contract:
[docs/specs/](docs/specs/2026-12-11-padaccheda-web-design.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/acquisition`, `src/preprocessing`, `src/analysis`, `src/segmentation` | Phase I pipeline |
| `src/padaccheda/` | Phase II: data, models, evaluation, dictionary, API |
| `web/` | Vākya frontend (Next.js) |
| `deploy/api/` | Staging script and config for the API on Vercel |
| `tests/` | Automated tests (`pytest tests -q`) |
| `results/` | Metrics, tables and plots |
| `docs/` | Phase I and Phase II documentation |
| `report/` | Phase I report |

Data and model files are tracked with DVC, not git.

## Setup

Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
dvc pull                           # data and model files
```

**Phase I**

```bash
pip install -r requirements.txt
```

**Phase II.** Install PyTorch for your CUDA version first.

```bash
pip install -r requirements-phase2.txt
pytest tests -q
uvicorn src.padaccheda.api:app --port 8000     # API with all three models
```

**Web app**

```bash
cd web
npm install
npm run dev                        # http://localhost:3000, uses the API on :8000
```

To retrain, evaluate and regenerate every table, follow
[docs/PADACCHEDA.md §9](docs/PADACCHEDA.md#9-reproduce).

## Deployment

Both parts run on Vercel's free tier.

| Part | Vercel project | How it deploys |
|---|---|---|
| Frontend (`web/`) | `vakya` | From the repository; `NEXT_PUBLIC_API_URL` points at the API |
| API | `vakya-api` | `python deploy/api/stage.py`, then `cd deploy/api && vercel deploy --prod` |

The hosted API runs NumPy versions of the LSTMs (`PADACCHEDA_RUNTIME=lite`),
because PyTorch does not fit in a Vercel function. ByT5 also has a NumPy
int8 version with the same accuracy, but at 304 MB it exceeds Vercel's
225 MB limit, so online it is shown as unavailable. See
[docs/PADACCHEDA.md §7.2](docs/PADACCHEDA.md#72-deployment-lstm_numpypy-byt5_numpypy-deployapi).

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| AI4Bharat Sangraha | Phase I corpus, LM pretraining, FastText | as published by AI4Bharat |
| Digital Corpus of Sanskrit (pinned commit) | Segmentation pairs, lemmas, glosses | CC BY 4.0 |
| Monier-Williams (Cologne XML) | Dictionary senses | CC BY-NC-SA 3.0 (non-commercial) |

Text is UTF-8, NFC-normalised Devanagari.

## Stack

Python, PyTorch, Hugging Face Transformers, NumPy, FastAPI, DVC (DagsHub
remote), Next.js, TypeScript, Tailwind, Vercel.
