# Vākya web app

The reading interface for Padaccheda: a Reader (`/`) that splits Sanskrit
text with the trained models and looks words up, and a Research Lab
(`/research`) that presents the evaluation.

```bash
npm install
cp .env.example .env.local   # point NEXT_PUBLIC_API_URL at the API
npm run dev                  # http://localhost:3000
```

The Reader needs the API running (from the repository root):

```bash
uvicorn src.padaccheda.api:app --port 8000
```

The Research Lab is static. Its data, `src/data/research.json`, is generated
from the committed results and should not be edited by hand:

```bash
python -m src.padaccheda.export_web   # from the repository root
```

| Path | Purpose |
|---|---|
| `src/lib/api.ts` | Typed API client; mirrors the schemas in `src/padaccheda/api.py` |
| `src/lib/research.ts` | Types for `research.json`, checked at build time |
| `src/components/reader/` | Input, word chips, sandhi view, comparison, lexical explorer |
| `src/components/research/` | Charts and layout blocks for the Research Lab |

Checks: `npx tsc --noEmit`, `npm run lint`, `npm run build`.
