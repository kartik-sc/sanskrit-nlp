# Padaccheda: Neural Sanskrit Word Segmentation (Phase II)

## 1. Goal

Sanskrit is written with sandhi: neighbouring words fuse and change at their
boundaries (`रामोऽपि` = `रामः` + `अपि`), and compounds are written as one
token. Phase I showed what this does to statistics: 85.6% of word types occur
only once and the top 1,000 types cover only 26% of running text.

Padaccheda ("word division") reverses this. Given a sandhied line, it
writes the separate words in their unsandhied forms, with compound members
joined by hyphens, and lets a reader look each word up in a dictionary:

```
input : कर्मण्येवाधिकारस्ते मा फलेषु कदाचन
output: कर्मणि एव अधिकारः ते मा फलेषु कदाचन
```

The project compares three systems on identical data:

1. an identity baseline (output = input);
2. a character-level LSTM encoder-decoder trained from scratch, with and
   without initialisation from a language model pretrained on the Phase I
   corpus;
3. a fine-tuned pretrained byte-level transformer, `google/byt5-small`.

## 2. Data

### 2.1 Source

Supervised pairs come from the **Digital Corpus of Sanskrit** (DCS, Oliver
Hellwig, CC BY 4.0), CoNLL-U dump at commit
`8aeed5a1343d0e48b64eb32af8c00e8c6eb29359` of
https://github.com/OliverHellwig/sanskrit. Each sentence gives the original
sandhied line (`# text`) and, for every word, its unsandhied form
(`Unsandhied=`), lemma and morphology. Range rows (`1-4`) mark which words
are written together as one token.

The source is always the original line. Targets are never built by deleting
spaces from the unsandhied words.

### 2.2 Target format

Words are separated by spaces; members of a compound are joined by `-`
(the convention of Hellwig & Nehrdich, 2018). A hyphen is only placed inside
one source token.

```
source: जाह्नवीफेनलेखेव यन्मूर्धनि
target: जाह्नवी-फेन-लेखा इव यद्-मूर्धनि
```

Every target word and compound member is aligned with its DCS lemma, which
feeds the dictionary index (section 6).

### 2.3 Filtering

| Step | Lines |
|---|---:|
| DCS sentences (all works) | 770,945 |
| Excluded: Vedic texts (DCS time slot 1) | 174,934 |
| Dropped: source not valid IAST or no exact round trip to Devanagari | 571 |
| Dropped: target not valid IAST | 6,550 |
| Dropped: source longer than 256 characters | 1,918 |
| **Kept** | **586,972** |

* **Vedic texts are excluded.** Their sandhi and vocabulary differ from the
  classical, epic, purāṇic and commentary texts that make up the Phase I
  corpus and most reading material.
* **Script.** All models read and write NFC Devanagari, the script of the
  Phase I corpus. Lines are transliterated from IAST and must survive
  IAST → Devanagari → IAST unchanged. Rejected lines contain lacunae (`_`),
  editorial brackets, digits or damaged accent codes. An avagraha is written
  attached to the preceding word (`हितोपदेशोऽयं`), as in printed Devanagari
  and in Phase I.

### 2.4 Splits

Splits are by **work**, so every test line comes from texts the models never
saw. Works are visited in a seeded random order (seed 13) and assigned to
test, then validation, until each holds 10% of the lines; works larger than
2% of the data always go to training (the Mahābhārata alone is 28.4% of the
kept lines, the Rāmāyaṇa 6.7%).
Duplicate lines (same letters, ignoring spaces and avagraha) are removed
within and across splits, keeping the copy in the earlier split.

| Split | Lines | Works | Words | Words + compound members | Duplicates removed |
|---|---:|---:|---:|---:|---:|
| train | 447,311 | 113 | 2,721,661 | 3,254,220 | 20,184 |
| val | 56,189 | 34 | 364,857 | 448,893 | 2,955 |
| test | 55,446 | 58 | 361,826 | 462,236 | 4,887 |

Each split file is shuffled with the seed, so its first N lines are a
random sample. All experiments train on the first **50,000** training pairs
(or 5,000 in the small-data runs) and are scored on the first **5,000**
test lines.

The **Bhagavadgītā is not in DCS** (Mahābhārata book 6 skips chapters
23–40), so it is unseen by every model and is used for the demo.

### 2.5 Overlap with Phase I

78 test, 283 validation and 1,661 training lines also occur verbatim in the
Phase I sentences (comparison on letters only). Phase I text is used for
language-model pretraining, so section 3.3 removes these from it.

## 3. Models

### 3.1 Identity baseline

Returns the input unchanged. It shows how much of the target is already
correct before any splitting.

### 3.2 Character LSTM splitter (`lstm.py`)

* Shared character embedding (128) over a 65-symbol vocabulary built from
  the training split.
* Encoder: 2-layer bidirectional LSTM (256 per direction).
* Decoder: 2-layer LSTM (256) with Luong "general" attention over the encoder
  states. The decoder sees only the previous character, so training runs it
  over the whole target in one call; inference is greedy.
* 3.77M parameters. AdamW (lr 1e-3), gradient clipping 1.0, batch 64,
  early stopping on validation member F1 (patience 3).

### 3.3 Phase I pretraining (`prepare_lm.py`, `train_lm.py`)

A forward character language model (embedding 128 + one LSTM layer of 256)
is trained on the Phase I sentences. Its shapes match the splitter's
embedding and the forward direction of its first encoder layer, so those
five tensors are copied exactly (`transfer_lm_weights`); everything else
starts random. The random-init and Phase I runs differ only in this step.

The Phase I text is brought into the splitter's input domain: NFC, avagraha
attached, Vedic accents removed, dandas, digits and punctuation turned into
spaces. Lines with Latin letters are dropped (1,617), and so is any line
whose text, or any danda-separated half of it, matches a DCS validation or
test line (471 lines). This leaves 104,946 training lines (7.0M characters)
and 5,523 for validation. The model reaches 2.86 bits per character on
held-out text (unigram entropy: 4.81 bits).

### 3.4 ByT5-small (`train_byt5.py`)

`google/byt5-small` (300M parameters) reads raw UTF-8 bytes, so it needs no
vocabulary and handles any Devanagari input, at the cost of three positions
per character. It is fine-tuned on the same 50,000 pairs for 3 epochs with
Adafactor (lr 1e-3, 200 warmup steps, cosine decay), effective batch 32,
bf16 autocast and gradient checkpointing; the best validation checkpoint is
kept.

## 4. Evaluation (`metrics.py`, `evaluate.py`)

Gold and predicted lines get the same normalisation (NFC, single spaces).

* **Word P/R/F1** (micro): words are space-separated. A predicted word counts
  only if it is matched in the longest common subsequence of the two word
  lists, so words must also be in the right order.
* **Member P/R/F1**: the same, splitting on spaces and hyphens, so compound
  splitting counts too. This is the main metric.
* **Exact match**: the whole line is right.
* **Character error rate**: edit distance / gold length.
* Scores are also reported on **changed** lines only, where gold differs from
  the input (98% of test lines).

## 5. Results

### 5.1 Main comparison (5,000 test lines from unseen works)

| System | Parameters | Train pairs | Exact | CER | Word F1 | Member F1 | ms / line |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity | – | – | 0.021 | 0.170 | 0.406 | 0.353 | 0 |
| LSTM, random init | 3.8M | 5k | 0.259 | 0.163 | 0.726 | 0.712 | 0.9 |
| LSTM, Phase I init | 3.8M | 5k | 0.261 | 0.189 | 0.713 | 0.705 | 0.9 |
| LSTM, random init | 3.8M | 50k | 0.464 | 0.126 | 0.820 | 0.819 | 0.9 |
| LSTM, Phase I init | 3.8M | 50k | 0.511 | 0.104 | 0.844 | 0.845 | 0.9 |
| **ByT5-small** | 300M | 50k | **0.533** | **0.052** | **0.877** | **0.880** | 42.9 |

Seed 13, 5,000 test lines. Source: `results/padaccheda/comparison_test.csv`.
Latency is greedy decoding in batches (64 lines for the LSTM, 32 for ByT5) on
an idle RTX 4060. ByT5 trained for 93 minutes (3 epochs; best validation
member F1 0.867); each LSTM trained in about 5 minutes (~18 s per epoch).

ByT5 is the most accurate system: 4.2 member-F1 points above the seed
average of the Phase I LSTM (0.838) and 3.5 above its best seed (0.845). It
is about 80 times larger and 50 times slower per line. Both models were
trained on the same 50,000 pairs; ByT5 starts from byte-level pretraining on
general web text, so its advantage is not attributable to architecture
alone.

### 5.2 Effect of Phase I pretraining

With 50,000 training pairs, initialising the encoder from the Phase I
language model raises member F1 in every one of three seeds (section 5.4):
by **1.8 points on average** (range +1.1 to +2.6). For seed 13 it also raises
exact match from 46.4% to 51.1% and lowers the character error rate from
12.6% to 10.4%. With 5,000 pairs it makes no measurable difference (−0.7 F1,
one seed).

The gain grows with line length (member F1, 50k models):

| Source length (chars) | Lines | Random init | Phase I init | Δ |
|---|---:|---:|---:|---:|
| 0–25 | 251 | 0.842 | 0.853 | +0.011 |
| 26–50 | 3,669 | 0.879 | 0.895 | +0.016 |
| 51–100 | 796 | 0.812 | 0.844 | +0.032 |
| > 100 | 284 | 0.610 | 0.666 | +0.056 |

The table above is seed 13; the 5k rows and the length breakdown are single
runs.

### 5.3 Errors

* **Long lines (LSTM).** All LSTMs lose accuracy sharply above 100
  characters. On 3.5–5.8% of lines the output length is under half or over
  1.5× the gold length: the decoder loses its place, then stops early or
  produces text that is not in the input. ByT5 holds up much better (member
  F1 0.827 above 100 characters against 0.666 for the best LSTM) and has
  such length failures on 2.0% of lines.
* **What ByT5 gets wrong.** 2,333 of 5,000 lines are not an exact match. By
  how the line differs from the gold: 660 have the same letters with word or
  compound boundaries in different places; 754 have the same number of
  words with different letters; 906 differ in both; 13 differ only by
  nasal spelling (anusvara versus class nasal).
* **Compound boundaries are partly convention.** DCS splits some compounds
  and not others, and writes some first members in a form the model cannot
  guess (`तद्-श्रोतारः` for `तच्छ्रोतारः`, where the model writes
  `तत् श्रोतारः`). Many "errors" are therefore reasonable alternatives, so exact
  match is a strict measure and word/member F1 is more informative.
* **Annotation noise.** A small number of DCS analyses are inconsistent
  (e.g. `स्यान्नरकव्यथा` analysed as `स्यन् नरक-व्यथा`).
* **Unseen text.** On the three Gītā verses of the demo, the LSTM and ByT5
  make the same two mistakes: `भूर्मा` is left unsplit (should be `भूः मा`)
  and the vocative `सञ्जय` becomes `संजयैः`. The rest of the three lines is
  split correctly. A word with no dictionary match is shown in the app as
  "not in the dictionary", which makes such cases visible.

### 5.4 Seeds

Each 50k LSTM setting was trained with three seeds (13, 1, 2); seed changes
weight initialisation and batch order, the data stays fixed.

| System | Seeds | Member F1 mean | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| LSTM, random init | 3 | 0.820 | 0.010 | 0.811 | 0.831 |
| LSTM, Phase I init | 3 | 0.838 | 0.010 | 0.827 | 0.845 |
| Phase I − random, paired by seed | 3 | **+0.018** | 0.008 | +0.011 | +0.026 |

Source: `results/padaccheda/seeds_test.csv`. The seed-to-seed spread of one
setting (std 0.010) is as large as the gap between settings, so a single run
could not have shown the effect; the paired difference is positive in all
three pairs. Three seeds is a small sample: this supports "Phase I
pretraining helps at 50k pairs", not a precise effect size. ByT5 was trained
once.

### 5.5 Which model to use

The three models answer three different questions:

| Question | Model | Basis |
|---|---|---|
| Best predictive performance | ByT5-small | Highest test member F1 (0.880), word F1 (0.877) and exact match (53.3%), lowest CER (5.2%) |
| Best lightweight model | LSTM, Phase I init | 0.845 against 0.819 from scratch; higher in all three seeds (mean 0.838 against 0.820) |
| Recommended online | LSTM, Phase I init | 0.03–0.14 s per verse on the hosted CPU, against 7.5–8.4 s and 1.25 GB of memory for ByT5 (section 7.2) |

ByT5 is not the online default for reasons of cost, not accuracy: it is the
better splitter on every metric, by 3.5 member-F1 points. The site runs on a
free plan with one shared vCPU and 4 hours of CPU a month, which covers about
1,900 ByT5 verses, so it starts with the Phase I LSTM and offers ByT5 one
click away and in every comparison. On a local machine (section 7.3) the API
defaults to the most accurate model it has loaded, which is ByT5.

## 6. Dictionary lookup (`lexicon.py`)

One SQLite file (`data/padaccheda/lexicon.sqlite`) holds:

* **forms**: unsandhied form → lemma candidates with counts, from the DCS
  *training* split only (201,119 forms);
* **lemmas**: DCS lemma → grammar and short English meanings (180,169
  lemmas, CC BY 4.0);
* **mw**: Monier-Williams (1899) senses, from the Cologne XML (2020 revision,
  CC BY-NC-SA 3.0); headwords converted from SLP1, citations removed and
  embedded Sanskrit given in IAST (194,083 headwords, up to 8 senses each).

Candidates are ranked by how often the form had that lemma in training. A
form never seen in training but which is itself a headword (common for
compound members) is offered as its own lemma; anything else is reported as
unknown. Glosses are possible dictionary meanings, not a translation in
context.

Coverage of the gold words of 5,000 test lines (41,894 words and compound
members): form seen in training 94.4%, any candidate 95.3%, at least one
gloss 95.2%, a Monier-Williams gloss 91.8%.

## 7. Reading assistant (`pipeline.py`, `app.py`)

The pipeline accepts Devanagari or IAST, normalises it as in training,
passes dandas, verse numbers and punctuation through untouched, and splits
only the Sanskrit runs (long runs are cut at spaces into chunks of at most
200 characters). The Gradio app shows the split text and the words as
buttons; selecting one shows its lemma candidates, how often each occurred
in DCS, DCS meanings and Monier-Williams senses, or "not in the dictionary".

Screenshots (LSTM with Phase I initialisation, unseen Bhagavadgītā verse):

![Split text and word buttons](img/app_2_split.png)
![Lemma candidates for a selected word](img/app_3_lookup.png)
![Monier-Williams senses expanded](img/app_4_monier_williams.png)
![IAST input converted to Devanagari and split](img/app_5_iast_input.png)

The second screenshot shows an error the app does not hide: the model wrote
`संजयैः` for the vocative `संजय`.

### 7.1 Vākya web app (`api.py`, `web/`)

**Vākya** is the reading interface built on this pipeline: a FastAPI service
(`src/padaccheda/api.py`) and a Next.js app (`web/`) with two pages. The full
design and the frozen API contract are in
[specs/2026-12-11-padaccheda-web-design.md](specs/2026-12-11-padaccheda-web-design.md).

- **Reader** (`/`). Reader mode runs one model, chosen in a switch that
  starts on the server's default (ByT5 locally, the Phase I LSTM online; see
  section 5.5) and says what each model is for; Compare mode runs every
  loaded model. Words and compound members are
  buttons; the right-hand panel shows lemma candidates with their DCS
  frequency, DCS glosses and Monier-Williams senses. Output can be shown in
  Devanagari or IAST.
- **Sandhi view.** A diff between input and output over grapheme clusters
  (`sandhi.py`), so conjuncts and vowel signs are never cut. Rewritten spans
  show the input above the output; inserted word (`·`) and compound (`-`)
  boundaries are marked. It shows what the model changed, not which sandhi
  rule applies.
- **Research Lab** (`/research`). Problem, data and method, the Phase I corpus
  contribution, architectures, training curves, evaluation and error
  analysis. Every number comes from `web/src/data/research.json`, which
  `python -m src.padaccheda.export_web` builds from the committed results.

![Reader: Gītā 2.47 split by the Phase I LSTM, a compound member looked up](img/web_reader.png)
![Sandhi view of the same verse](img/web_sandhi.png)
![Compare mode: the two deployed LSTMs agree on this verse](img/web_compare.png)
![Research Lab: evaluation](img/web_research_evaluation.png)

The error analysis (`analysis.py`) puts every wrong test line in one class.
For ByT5, 1,673 of 2,333 errors change letters (a merged sound restored
wrongly), 631 put a boundary in the wrong place, and 29 swap a compound
boundary for a word boundary. Some lines count as errors only because DCS
leaves a word of the source unanalysed.

Single verses take about 2–4 s with ByT5 and 0.1–0.3 s with the LSTMs on the
development GPU: generation is byte by byte and not batched here, unlike the
42.9 ms/line measured over batches of test lines.

The interface is ink on paper with one colour, vermilion, used only for what
the model restored, the current selection and the best result. A result is
revealed by a red hairline crossing it; the words then spring apart from
where they were fused, and the characters the model restored settle into
red. Tiro Devanagari Sanskrit sets the Sanskrit; there are no cards, icons or
gradients.

### 7.2 Deployment (`lstm_numpy.py`, `byt5_numpy.py`, `deploy/`)

Everything runs on Vercel's free (Hobby) plan, in three projects:

| Project | What | Size |
|---|---|---|
| `vakya` | The Next.js site (`web/`), built from the repository | static |
| `vakya-api` | LSTMs and the dictionary (`deploy/api`), Python function | 105 MB |
| `vakya-byt5` | ByT5 alone (`deploy/byt5`), Python function | 304 MB |

PyTorch does not fit in a Python function, and nothing in serving needs it:
both splitters are reimplemented in NumPy and the API loads them with
`PADACCHEDA_RUNTIME=lite`. Nothing on that path imports torch (a test checks
this).

* **LSTM** (`lstm_numpy.py`): the greedy decoder on weights exported to
  `.npz` (15 MB each). Against PyTorch on the first 500 test lines it gives
  identical output on 100% (Phase I init) and 99.8% (random init) of lines;
  the one difference is a near-tie at a compound boundary.
* **ByT5** (`byt5_numpy.py`): the T5 encoder and a greedy decoder with a
  key/value cache, on weights stored as int8 with one scale per output row
  and widened to float32 at load. Quantisation costs nothing measurable.
  In one paired run on the 5,000 test lines (`byt5_numpy --check`, GPU,
  batches of 16), the model was scored as trained and again with every
  matrix rounded exactly as exported:

  | ByT5-small, 5,000 test lines | Member F1 | Word F1 | Exact | CER |
  |---|---|---|---|---|
  | Weights as trained | 0.8803 | 0.8773 | 53.4% | 5.2% |
  | int8 weights | 0.8805 | 0.8774 | 53.3% | 5.1% |

  The two give the same output on 99.0% of lines, and the NumPy model
  reproduces the int8 PyTorch model token for token on 200 of 200 test lines.
  The first row differs from section 5.1 (0.8802) in the fourth decimal only
  because section 5.1 decodes in batches of 32: padding changes bf16
  rounding.

ByT5 is its own project for two reasons. Its 304 MB of weights exceed the
standard 225 MB for a function's own files, so it relies on Vercel's large
functions (beta, enabled by `"fluid": true` in `deploy/byt5/vercel.json`).
And it takes seconds per verse and 1.2 GB of memory, which must never slow
down or crowd out the LSTMs. The site sends ByT5 requests there when
`NEXT_PUBLIC_BYT5_API_URL` is set, and merges the two servers in `/health`
and Compare.

Measured on Vercel (1 vCPU, 2 GB, region `bom1`), Gītā verses of 81–88
characters:

| | ByT5 (`vakya-byt5`) | LSTM (`vakya-api`) |
|---|---:|---:|
| Weights on disk | 304 MB (int8) | 15 MB each |
| Model load, first request | 0.9–1.0 s | at start-up |
| Peak memory of an instance | 1,251 MB of 2,048 | – |
| One verse, warm | 7.5–8.4 s | 0.03–0.14 s |
| Short line (37 characters) | 4.2 s | – |

The model loads on the first `/split`, so `/health` answers at once; a warm
instance keeps it. Requests are bounded:

* at most 600 characters (`PADACCHEDA_MAX_TEXT`), about 30 s of work;
* one inference at a time per instance; a request that cannot start
  within 20 s gets a 503 (`PADACCHEDA_QUEUE_SECONDS`);
* a function timeout of 90 s; a failed inference returns a 500 that names
  the model, and the site shows it in that model's row;
* each visitor may make 6 ByT5 requests a minute, and 30 to the LSTM API
  (`PADACCHEDA_RATE_LIMIT`), so one person cannot use up the month's CPU;
  a request over the limit gets a 429 with `Retry-After`, and the site shows
  how long to wait. Counts are kept per warm instance, so this is a guard,
  not an exact global quota.

**Cost.** The Hobby plan includes 4 hours of active CPU a month for the
whole account. At about 7.5 s per verse, ByT5 can serve roughly 1,900
verses a month; the LSTMs cost almost nothing. If the allowance runs out,
Vercel pauses the account's functions, the LSTM API included, until the
next period, so heavy public use of ByT5 needs watching.

**Float32 matters.** An early version computed `gelu` with a NumPy float64
constant, which silently promoted every activation to float64; NumPy then
converted each float32 weight matrix on every product, and a verse took
40 s on one thread. With a Python float constant it takes 4 s on the same
laptop core (a test now checks the dtype).

The lexicon and weights are DVC-tracked, not in git, so Vercel cannot build
the API projects from the repository; `deploy/stage.py` copies the modules
each one imports, and its data and weights, into its directory, and the CLI
uploads that:

```bash
python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_phase1_50k.pt --check 500
python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_random_50k.pt --check 500
python -m src.padaccheda.byt5_numpy models/padaccheda/byt5 --check 5000 --parity 200
python deploy/stage.py api  && (cd deploy/api  && vercel deploy --prod)
python deploy/stage.py byt5 && (cd deploy/byt5 && vercel deploy --prod)
```

`/health` reports which models a server has loaded, and the Reader only
offers those.

### 7.3 Offline mode (`start-local.ps1`)

The whole application also runs on one machine with no internet:

```powershell
.\start-local.ps1        # Ctrl+C stops it
```

The script checks that the checkpoints and dictionary are present, then:

* starts the PyTorch API with all three models from their local
  checkpoints, on the GPU when CUDA is available and otherwise the CPU,
  with the Hugging Face libraries forced offline;
* builds the site once for that local API (again only when the address
  changes) and serves it with `next start`;
* opens the browser.

The fonts are bundled in `web/src/app/fonts`, the research figures come
from `research.json` and the charts render locally, so neither the build
nor a visit fetches anything from the internet. This was tested by
blocking every non-local connection in both Python and Node while building
and using the app (split, sandhi view, compare, lookup, research page):
no connection was attempted and every browser request went to
`127.0.0.1`. The first setup (`pip install`, `dvc pull`, `npm ci`) does
need the internet.

## 8. Related-passage search (`retrieval.py`)

A bonus that reuses the Phase I text directly. FastText (skip-gram, 100
dimensions, character n-grams 3–6, 300k hash buckets, 30 epochs) is trained on the Phase I
training lines only; a passage is the IDF-weighted mean of its word vectors,
and search ranks passages by cosine similarity. This is
*embedding-based similarity*: passages that use similar words, not proven to
mean the same thing.

```bash
python -m src.padaccheda.retrieval build
python -m src.padaccheda.retrieval search "अहिंसा परमो धर्मः सत्यं वद"
python -m src.padaccheda.retrieval evaluate
```

Word neighbours are sensible and mostly inflectional: `धर्मः` → `अधर्मः`,
`धर्मतः`, `धर्मे`; `गच्छति` → `आगच्छति`, `नागच्छति`, `नोपगच्छति`.

One thing is measured: whether a held-out passage can be found again from a
random half of its words (1,000 queries over 110,469 indexed passages;
FastText never saw the held-out passages).

| Method | recall@1 | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|---:|
| FastText, IDF-weighted mean | 0.781 | 0.886 | 0.909 | 0.827 |
| TF-IDF word overlap (baseline) | 0.986 | 1.000 | 1.000 | 0.992 |

Plain word overlap is better at this task, as expected, since the query
words appear verbatim in the target. The test shows the embeddings are
usable, not that they find related passages better than keyword search. No
labelled "related passage" data exists, so that claim is not tested. In
spot checks the results are mixed: a query on `सत्यं` / `धर्मः` returned
passages about truth and dharma, while a query about the sun and darkness
returned mostly unrelated lines. Training
length mattered a great deal on this small corpus (~0.7M tokens): at 5
epochs recall@1 was 0.12, at 30 it is 0.78 (300,000 n-gram hash buckets;
the gensim default of 2M gave the same quality at six times the file size).

## 9. Reproduce

Python 3.13 and a CUDA GPU (developed on an 8 GB RTX 4060). Install PyTorch
for your CUDA version first, then:

```bash
pip install -r requirements-phase2.txt
dvc pull                      # data/padaccheda/*

# rebuild the data instead of pulling it
git clone https://github.com/OliverHellwig/sanskrit dcs-repo
git -C dcs-repo checkout 8aeed5a1343d0e48b64eb32af8c00e8c6eb29359
python -m src.padaccheda.build_dataset --dcs-conllu dcs-repo/dcs/data/conllu
python -m src.padaccheda.prepare_lm
python -m src.padaccheda.lexicon --dcs-dictionary dcs-repo/dcs/data/conllu/lookup/dictionary.csv \
    --mw-xml mwxml/xml/mw.xml   # mwxml.zip from the Cologne MW download page

# models
python -m src.padaccheda.train_lm --epochs 40 --patience 3
python -m src.padaccheda.train_lstm --out models/padaccheda/lstm_random_50k.pt \
    --history results/metrics/padaccheda_lstm_random_50k_history.json
python -m src.padaccheda.train_lstm --init-lm models/padaccheda/lm.pt \
    --out models/padaccheda/lstm_phase1_50k.pt \
    --history results/metrics/padaccheda_lstm_phase1_50k_history.json
# (--train-size 5000 and *_5k names for the small-data runs)
python -m src.padaccheda.train_byt5 --out models/padaccheda/byt5
# seeds 1 and 2 of the 50k LSTM runs: add --seed N and a _sN suffix to --out/--history,
# and --name lstm_<init>_50k_sN when evaluating, e.g.
python -m src.padaccheda.train_lstm --seed 1 --out models/padaccheda/lstm_random_50k_s1.pt     --history results/metrics/padaccheda_lstm_random_50k_s1_history.json
python -m src.padaccheda.retrieval build          # FastText for section 8

# evaluation, tables and plots
python -m src.padaccheda.evaluate --system identity --name identity
python -m src.padaccheda.evaluate --system lstm --checkpoint models/padaccheda/lstm_phase1_50k.pt --name lstm_phase1_50k
python -m src.padaccheda.evaluate --system byt5 --checkpoint models/padaccheda/byt5 --name byt5
python -m src.padaccheda.report
python -m src.padaccheda.retrieval evaluate

python -m src.padaccheda.analysis              # error classes and examples
python -m src.padaccheda.export_web            # web/src/data/research.json

# web app: API, then the Next.js frontend (see web/README.md)
uvicorn src.padaccheda.api:app --port 8000
cd web && npm install && npm run dev           # http://localhost:3000

# quick Gradio demo
python -m src.padaccheda.app --system byt5 --checkpoint models/padaccheda/byt5

pytest tests -q
```

## 10. Limitations

* Results are on DCS text. DCS lines are short (mean 49 characters in test),
  cleanly edited and in DCS orthography; OCR-noisy Phase I text is harder and
  has not been scored, because there is no gold segmentation for it.
* Three seeds for the 50k LSTM runs, one for everything else (ByT5, the 5k
  runs); no confidence intervals.
* The ByT5-versus-LSTM comparison mixes architecture with pretraining: ByT5
  arrives pretrained on web text, the LSTM only has the Phase I text.
* The models see one line at a time. Sandhi across line boundaries, and
  meaning, are not modelled.
* Lemma candidates come from DCS training annotations and are ranked by
  frequency, not by context.
* Monier-Williams data is CC BY-NC-SA 3.0: the lexicon file and any
  deployment that shows its senses are for non-commercial use with
  attribution.

## 11. References

* O. Hellwig. *The Digital Corpus of Sanskrit (DCS)*, 2010–2024.
* O. Hellwig, S. Nehrdich. Sanskrit Word Segmentation Using Character-level
  Recurrent and Convolutional Neural Networks. EMNLP 2018.
* L. Xue et al. ByT5: Towards a Token-Free Future with Pre-trained
  Byte-to-Byte Models. TACL 2022.
* M.-T. Luong, H. Pham, C. Manning. Effective Approaches to Attention-based
  Neural Machine Translation. EMNLP 2015.
* M. Monier-Williams. *A Sanskrit-English Dictionary*, 1899. Cologne Digital
  Sanskrit Dictionaries, https://www.sanskrit-lexicon.uni-koeln.de/.
