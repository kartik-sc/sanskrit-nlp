# Vākya web app

The reading interface for Padaccheda: a Reader (`/`) that splits Sanskrit
text with the trained models and looks words up, and a Research page
(`/research`) that presents the evaluation.

```bash
npm install
cp .env.example .env.local   # point NEXT_PUBLIC_API_URL at the API
npm run dev                  # http://localhost:3000
```

The Reader needs the API (from the repository root), either the full
PyTorch one or the torch-free one that is deployed:

```bash
uvicorn src.padaccheda.api:app --port 8000                 # all models, needs torch
cd deploy/api && uvicorn app:app --port 8000               # as on Vercel, after deploy/stage.py
```

`..\start-local.ps1` runs the whole thing offline in one step: the PyTorch
API on the GPU (or CPU), and a production build of this app pointed at it.

Online, ByT5 is served by its own project (`deploy/byt5`) because it does
not fit beside the LSTMs. Setting `NEXT_PUBLIC_BYT5_API_URL` sends ByT5
requests there; `/health` and Compare then combine the two servers, and a
ByT5 failure is shown in its row instead of failing the whole comparison.

Fonts (Schibsted Grotesk, IBM Plex Mono, Tiro Devanagari Sanskrit) are in
`src/app/fonts` under the SIL Open Font License, so neither a build nor a
visit needs a font CDN.

The Research page is static. Its data, `src/data/research.json`, is
generated from the committed results and should not be edited by hand:

```bash
python -m src.padaccheda.export_web   # from the repository root
```

## Design

Ink on paper and one colour, vermilion, used the way a scribe uses red ink:
only for what the model restored, what is selected and the best result.
Tiro Devanagari Sanskrit sets the Sanskrit (and the wordmark), Schibsted
Grotesk the interface, IBM Plex Mono the labels and figures. Layout is a
grid of hairline rules, with no cards, shadows or icons.

One effect carries the interface: a result is cut open. A red hairline
crosses the output, the words spring apart from where they were fused,
and the characters the model restored settle into red (`lib/annotate.ts`
maps the alignment onto the words). Everything respects
`prefers-reduced-motion`.

| Path | Purpose |
|---|---|
| `src/lib/api.ts` | Typed API client; mirrors the schemas in `src/padaccheda/api.py` |
| `src/lib/annotate.ts` | Marks restored characters in each word and compound member |
| `src/lib/research.ts` | Types for `research.json`, checked at build time |
| `src/components/reader/` | Reader, cut animation, words, sandhi view, comparison, dictionary |
| `src/components/research/` | Charts and layout blocks for the Research page |

Checks: `npx tsc --noEmit`, `npm run lint`, `npm run build`.
