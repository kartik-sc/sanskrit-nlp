# Vākya web app (Padaccheda) — design

Status: approved, architecture frozen, implemented (2026-12-11)

## Goal

**Vākya**, a sentence-oriented Sanskrit reading tool, puts the Padaccheda
segmentation models in front of a reader. Two pages:

- **Reader** (`/`): Devanagari or IAST input, model selection, sandhi
  visualisation, clickable word forms, lemma candidates with DCS and
  Monier-Williams meanings, and a three-model comparison.
- **Research Lab** (`/research`): problem statement, dataset and method, the
  Phase I corpus contribution, model architectures, training curves,
  comparative evaluation, and error analysis.

Dictionary lookup lives in the Reader's right-hand panel; Phase I corpus
statistics live in the Research Lab. The Gradio app (`src/padaccheda/app.py`)
remains for quick local model tests.

Out of scope: authentication, PostgreSQL, Redis, WebSockets, a separate
Lexicon page, a standalone corpus dashboard, semantic verse search.

## Architecture

```
web/ (Next.js, Vercel) ──HTTP──▶ src/padaccheda/api.py (FastAPI)
   │                                  ├─ Padaccheda pipeline × 3 models
   └─ src/data/research.json          └─ lexicon.sqlite (read-only)
      (static, from export_web.py)
```

- The API does inference and lookup only. It wraps the existing `Padaccheda`
  pipeline and `Lexicon` and adds no model logic.
- The Research Lab is static: `export_web.py` reads committed results and
  writes one JSON file into the web app, so the page works without the API.

## Backend

### Alignment (`src/padaccheda/sandhi.py`)

`align(source, output) -> list[Span]` runs `difflib.SequenceMatcher` over
**grapheme clusters** (`regex` `\X`), so conjuncts and vowel signs are never
cut. Each span has `kind`:

- `same`: copied unchanged;
- `boundary`: only a space or hyphen was inserted;
- `rewrite`: letters changed (restored sounds at a junction, or an error).

```
कर्मण्येवाधिकारस्ते → कर्मणि एव अधिकारः ते
कर्म | ण्येवा → णि एव अ | धिका | रस्ते → रः ते
धर्मक्षेत्रे → धर्म-क्षेत्रे:  "" → "-" is a boundary
```

The view is a diff, not grammatical analysis: it shows what the model changed,
never which sandhi rule applies, and the UI says so. Compound splitting is
shown as hyphen boundaries, matching how the training targets and the
member-level metric treat compounds.

### API (`src/padaccheda/api.py`) — frozen contract

Models load once at startup. Order is by validation member F1, best first; the
first loaded model is the server's `default_model`. Online, the site keeps the
LSTM API's default (the Phase I LSTM) even when the ByT5 server answers:
ByT5 is the most accurate model but too costly on the shared CPU to start
with (see PADACCHEDA.md, section 5.5).

| id            | checkpoint (under `PADACCHEDA_MODELS`) |
|---------------|----------------------------------------|
| `byt5`        | `byt5`                                 |
| `lstm-phase1` | `lstm_phase1_50k.pt`                   |
| `lstm-random` | `lstm_random_50k.pt`                   |

Environment: `PADACCHEDA_MODELS`, `PADACCHEDA_DATA`, `PADACCHEDA_ENABLED`
(comma-separated ids), `PADACCHEDA_ORIGINS` (CORS), `PADACCHEDA_RUNTIME`
(`torch` or `lite`), `PADACCHEDA_MAX_TEXT`, `PADACCHEDA_QUEUE_SECONDS` and
`PADACCHEDA_RATE_LIMIT` (see the module docstring).

**Reader mode** runs one model; **Compare mode** runs all loaded models.

`POST /split` `{ "text": str (1–2000), "model": id = "byt5" }` →

```jsonc
{
  "model": "byt5",
  "input": "कर्मण्येवाधिकारस्ते",          // normalised (IAST converted, NFC)
  "output": "कर्मणि एव अधिकारः ते",
  "output_iast": "karmaṇi eva adhikāraḥ te",
  "words": [{ "text": "कर्मणि", "iast": "karmaṇi" }],   // compounds hyphen-joined
  "alignment": [{ "source": "कर्म", "target": "कर्म", "kind": "same" }],
  "latency_ms": 41.2
}
```

`POST /compare` `{ "text": str }` → `{ "input": str, "results": [SplitResult, ...] }`

`GET /lookup/{word}` →

```jsonc
{
  "word": "अधिकारः", "iast": "adhikāraḥ",
  "candidates": [{
    "lemma": "अधिकार", "lemma_iast": "adhikāra", "lemma_id": 123,
    "dcs_frequency": 45,          // DCS analyses of this form as this lemma
    "grammar": "m", "dcs_glosses": ["..."], "mw_definitions": ["..."]
  }]
}
```

`dcs_frequency` is corpus evidence, not a contextual ranking; the UI labels it
that way.

`GET /health` → `{ "status": "ok", "models": [...loaded], "default_model", "lexicon": bool }`.
The Reader reads it to enable models and to show an offline state.

Errors: `422` for invalid input (empty, too long, unknown model id); `503` when
the requested model is not loaded or the server stays busy past the queue
timeout; `429` with `Retry-After` when a client exceeds the per-minute rate
limit; `500` naming the model when inference fails. An unknown word is `200` with no candidates.

## Research data

`python -m src.padaccheda.analysis` (needs the DVC predictions) writes
`results/padaccheda/analysis_test.json`: error classes per model
(`hyphen_vs_space`, `boundary`, `letters`) and example lines grouped by which
models got them right.

`python -m src.padaccheda.export_web` (standard library only, committed inputs
only) writes `web/src/data/research.json` with:

- provenance: git commit, DCS revision, split seed, excluded slots, licences;
- dataset filtering, deduplication and split statistics;
- Phase I corpus: size, cleaning stages, coverage, rank/frequency, top words;
- character LM data and curve;
- per model: experiment id, parameters, settings, training time, history;
- evaluation: comparison (P/R/F1, exact, CER, ms/line), by length, seeds;
- error classes and examples; lexicon and retrieval statistics.

`web/src/lib/research.ts` types the file; the build fails if they drift.
Nothing in the frontend hardcodes a result.

## Frontend (`web/`)

Next.js (App Router) + TypeScript, Tailwind, Recharts via the shadcn chart and
table components, Motion for the cut animation, and next-themes for light and
dark mode. Controls are plain buttons and radio groups, not component-library
widgets.

Brand: **Vākya** (वाक्य) with “Padaccheda / Sanskrit word segmentation” as the
subtitle. Direction: a rubricated instrument. Ink `#17130F` on paper `#F3EFE6`
(dark: `#ECE6D9` on `#13110E`) and one accent, vermilion `#C4341B` (dark
`#FF6B4F`), used only for restored characters, the selection and the best
result. Fonts: Tiro Devanagari Sanskrit (Sanskrit and wordmark), Schibsted
Grotesk (interface), IBM Plex Mono (labels, figures). Hairline rules on a grid;
no cards, shadows, gradients or icons.

Signature effect: a result is cut open. A red hairline crosses the output
(clip-path reveal), the words spring apart from their fused positions, and
the restored characters, found by mapping the alignment onto the words
(`web/src/lib/annotate.ts`), settle into red. Reduced motion shows the
result at once.

## Deployment

| component          | target                                                   |
|--------------------|----------------------------------------------------------|
| Next.js frontend   | Vercel project `vakya`, root directory `web/`            |
| FastAPI inference  | Vercel project `vakya-api` (Python function), CLI deploy of `deploy/api/` |
| Research updates   | GitHub Action `research-export` → commit → Vercel deploy |

- A root `.vercelignore` uploads only `web/` from CLI deploys.
- The hosted API runs `PADACCHEDA_RUNTIME=lite`: NumPy reimplementations of the
  models (`lstm_numpy.py`, `byt5_numpy.py`), no torch. `vakya-api` serves the
  two LSTMs and the lexicon; the 304 MB int8 ByT5 is a separate project,
  `vakya-byt5` (large functions, loaded on first use), which the site calls
  when `NEXT_PUBLIC_BYT5_API_URL` is set.
  `deploy/stage.py` stages code, lexicon and weights, which are DVC-tracked
  and so cannot be built from git.
- `NEXT_PUBLIC_API_URL` points the Reader at the API (default
  `http://127.0.0.1:8000`); the API must list the site in `PADACCHEDA_ORIGINS`.
- `lexicon.sqlite` contains Monier-Williams data (CC BY-NC-SA 3.0); any hosted
  copy carries that licence.

## Testing

- pytest: alignment, API with stub splitters and a temporary lexicon, error
  classes, example cases, export.
- `web/`: `tsc --noEmit`, `eslint`, `next build`; browser check of both pages
  (split, lookup, sandhi view, compare, IAST, dark mode, mobile).
