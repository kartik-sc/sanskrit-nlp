# Phase II in brief: Padaccheda and Vākya

This page explains, in plain words, everything built in Phase II: what
problem it solves, how the pipeline works, what the results are, and where
to find each piece. The full technical write-up is
[docs/PADACCHEDA.md](docs/PADACCHEDA.md).

**Try it:** https://vakya-nu.vercel.app (Reader and Research pages)

---

## 1. The problem in one example

In written Sanskrit, neighbouring words melt into each other. This is
called **sandhi**. Long compound words are also written as one block.

```
What is written : कर्मण्येवाधिकारस्ते
What it means   : कर्मणि  एव  अधिकारः  ते
                  (in action) (only) (right) (your)
```

A computer that splits text on spaces sees `कर्मण्येवाधिकारस्ते` as one
"word". Phase I showed the cost of this: 85.6% of word types in our corpus
appeared only once, because the same words keep showing up glued to
different neighbours.

**Padaccheda** ("cutting into words") undoes sandhi. It takes a line as
written and gives back the separate words in their dictionary-ready forms.
Compound members are joined with hyphens, and every word can be looked up
in a dictionary.

---

## 2. What was built

| Part | What it does | Where |
|---|---|---|
| Dataset builder | Turns the Digital Corpus of Sanskrit (DCS) into 586,972 "as written → split" training pairs | `src/padaccheda/build_dataset.py` |
| Three splitters | An LSTM trained from scratch, the same LSTM started from a Phase I language model, and a fine-tuned ByT5 transformer | `lstm.py`, `train_lstm.py`, `train_lm.py`, `train_byt5.py` |
| Evaluation | Scores every model on the same 5,000 lines from texts none of them saw | `evaluate.py`, `metrics.py`, `analysis.py` |
| Dictionary | Word → base form (lemma) → meanings, from DCS and Monier-Williams | `lexicon.py` |
| Passage search (bonus) | Finds passages that use similar words, with FastText trained on the Phase I corpus | `retrieval.py` |
| API | A web service that splits text and looks up words | `api.py` |
| Web app "Vākya" | A Reader to split and explore text, and a Research page with every result | `web/` |
| Hosting | The site and API run online for free on Vercel | `deploy/api/` |

---

## 3. The whole pipeline

```mermaid
flowchart TD
    DCS["1. DCS corpus<br/>770,945 annotated lines"] --> PAIRS["2. Clean and pair up<br/>586,972 pairs, split by work"]
    P1["Phase I corpus<br/>(Sangraha)"] --> LM["Character language model"]
    subgraph MODELS["3. Train three splitters"]
        M1["LSTM<br/>random start"]
        M2["LSTM<br/>Phase I start"]
        M3["ByT5-small<br/>fine-tuned"]
    end
    PAIRS --> MODELS
    LM -->|"copy weights"| M2
    MODELS --> EVAL["4. Score on 5,000 lines<br/>from unseen works"]
    MODELS --> API["6. FastAPI service"]
    DCS --> LEX["5. Dictionary<br/>DCS + Monier-Williams"]
    LEX --> API
    EVAL -->|"research.json"| WEB["7. Vākya web app"]
    API --> WEB
```

In words: we **build data** from DCS, **train** three kinds of model,
**score** them fairly on texts they never saw, and put the models and a
dictionary behind a **web app** that anyone can use.

---

## 4. Data

### Where it comes from

The **Digital Corpus of Sanskrit** (DCS) gives, for each line of many
Sanskrit texts, both the line as written and every word separated and
analysed. That is exactly the "question and answer" a model needs. The
version used is pinned to one commit, so the data can be rebuilt exactly.

### How it is cleaned

```mermaid
flowchart TD
    A["DCS lines: 770,945"] -->|"remove Vedic texts<br/>(different grammar): −174,934"| B["596,011"]
    B -->|"remove lines that do not convert<br/>cleanly to Devanagari: −7,121"| C["588,890"]
    C -->|"remove lines over 256 characters: −1,918"| D["Kept: 586,972 pairs"]
    D --> E["Split by work (whole texts)"]
    E --> TR["Train: 447,311 lines, 113 works"]
    E --> VA["Validation: 56,189 lines, 34 works"]
    E --> TE["Test: 55,446 lines, 58 works"]
```

### Why split by work

If lines from the same text appeared in both training and testing, a model
could score well just by remembering that text's style and names. So whole
texts go to one side only. **Every test line comes from a text the models
never saw.** Repeated lines were also removed across splits.

All models train on the same **50,000** pairs and are scored on the same
**5,000** test lines. The Bhagavadgītā is not in DCS, so it is unseen by
every model, which makes it a fair demo text.

---

## 5. The models

All three read a line as written and write out the split line, one
character at a time.

| Model | Simple description | Size |
|---|---|---:|
| **Identity** (baseline) | Copies the input unchanged. Shows how much is "already right". | none |
| **LSTM** | A small neural network that reads the line in both directions, then writes the split version while "looking back" at the input (attention). | 3.8M parameters |
| **LSTM + Phase I start** | The same network, but its reading layers start from a language model trained on our Phase I corpus, instead of from random numbers. | 3.8M |
| **ByT5-small** | A large Google transformer that reads raw bytes, pretrained on web text, then fine-tuned on our pairs. | 300M |

### How Phase I helps Phase II

```mermaid
flowchart LR
    P1["Phase I corpus<br/>104,946 clean lines"] --> LM["Character language model<br/>learns which letters follow which<br/>(2.86 bits per character)"]
    LM -->|"its embedding and first<br/>reading layer are copied"| ENC["LSTM splitter's<br/>reading layers"]
    ENC --> FT["Train the splitter<br/>on DCS pairs"]
```

The language model learns what Sanskrit letter sequences look like from the
Phase I text, which has no word-split answers. The splitter then starts
with that knowledge instead of from scratch. To keep the test fair, any
Phase I line that matches a DCS test or validation line was removed first.

---

## 6. How the models are scored

| Measure | What it means |
|---|---|
| **Member F1** (main measure) | How many words *and compound parts* the model got right, balancing "found the right ones" against "added wrong ones". 1.0 is perfect. |
| Word F1 | The same, counting whole words only. |
| Exact match | Share of lines where the *entire* line is perfect. A strict measure. |
| CER | Character error rate: share of letters that would need fixing. Lower is better. |

---

## 7. Results

Scores on 5,000 lines from texts no model saw:

| System | Member F1 | Exact match | CER | Speed (GPU) |
|---|---:|---:|---:|---:|
| Identity (no splitting) | 0.353 | 2.1% | 17.0% | n/a |
| LSTM, random start | 0.819 | 46.4% | 12.6% | 0.9 ms/line |
| LSTM, Phase I start | 0.845 | 51.1% | 10.4% | 0.9 ms/line |
| **ByT5-small** | **0.880** | **53.3%** | **5.2%** | 42.9 ms/line |

**What this shows:**

1. **All models learn the task.** Member F1 goes from 0.35 (doing nothing)
   to 0.82–0.88.
2. **Phase I pretraining helps.** Across three training runs with different
   random seeds, starting from the Phase I language model raised member F1
   **every time**, by **+1.8 points on average** (+1.1 to +2.6). The gain is
   largest on long lines (+5.6 points above 100 characters). With only 5,000
   training pairs it made no difference.
3. **ByT5 is the most accurate**, especially on long lines (0.827 against
   0.666 above 100 characters). It is about 80 times bigger and 50 times
   slower. It was also pretrained on far more text, so the gap is not due to
   architecture alone.
   **So which model is "best"?** ByT5 for accuracy. The Phase I LSTM is the
   best small model, and the one the website starts with online, because it
   is about 50 times cheaper to run on the free hosting. ByT5 was not
   rejected for being less accurate; it is one click away, and the default
   when the app runs on a laptop.
4. **Exact match looks low (about half)** because one wrong word anywhere
   fails the whole line, and DCS itself is not always consistent about where
   compounds are split. Member F1 is the fairer measure.

### What the mistakes look like

Of ByT5's 2,333 imperfect lines:

```mermaid
pie showData
    title ByT5 mistakes, by kind
    "Right letters, boundary in wrong place" : 660
    "Same word count, some letters wrong" : 754
    "Both kinds" : 906
    "Only nasal spelling differs" : 13
```

The LSTMs mostly fail on long lines, where they lose their place. Many
"mistakes" are acceptable alternative splits that DCS happens to write
differently.

---

## 8. Dictionary lookup

Each word the model produces can be looked up:

```mermaid
flowchart LR
    W["Word form<br/>e.g. कर्मणि"] --> F["Seen forms table<br/>(201,119 forms from DCS training)"]
    F --> L["Possible base forms (lemmas)<br/>ranked by how often DCS gives each"]
    L --> G1["DCS meanings<br/>(180,169 lemmas)"]
    L --> G2["Monier-Williams senses<br/>(194,083 headwords)"]
```

95.3% of the words in the test answers get at least one dictionary
candidate. The app always says these are *possible* meanings, not a
translation of the sentence.

---

## 9. Related-passage search (bonus)

FastText word vectors trained on the Phase I corpus turn a passage into a
vector, and the search returns passages with similar words. Tested by
hiding half of a passage's words and searching for it, it finds the right
passage first 78% of the time. Simple keyword matching does better on that
test (99%), since the query words appear in the passage word for word. It is
reported honestly as "similar wording", not "same meaning".

---

## 10. The Vākya web app

Vākya has two pages:

- **Reader**: paste a line in Devanagari or IAST and press *Split*.
  - Restored letters are shown in red.
  - Each word or compound part can be clicked to see its dictionary entry.
  - *Sandhi view* shows exactly which letters the model changed.
  - *Compare models* runs every available model on the same line.
- **Research**: the whole study (data, method, Phase I contribution,
  training curves, results, errors). Every number is read from
  `research.json`, which is generated from the committed results, so nothing
  is typed in by hand.

![Reader](docs/img/web_reader.png)

### What happens when you press *Split*

```mermaid
sequenceDiagram
    actor U as Reader
    participant W as Vākya website
    participant A as API
    participant M as Splitter model
    participant D as Dictionary

    U->>W: types a line, presses Split
    W->>A: POST /split {text, model}
    A->>A: clean input, keep punctuation and verse numbers aside
    A->>M: split the Sanskrit parts
    M-->>A: words and compound members
    A->>A: compare input and output letter by letter (sandhi view)
    A-->>W: words, changes, time taken
    W-->>U: split line, restored letters in red
    U->>W: clicks a word
    W->>A: GET /lookup/{word}
    A->>D: form → lemmas → meanings
    D-->>A: candidates with DCS and Monier-Williams senses
    A-->>W: entries
    W-->>U: dictionary panel
```

---

## 11. Running it online for free, and fully offline

### Online

```mermaid
flowchart LR
    U["Visitor's browser"] --> FE["vakya-nu.vercel.app<br/>Next.js site"]
    FE -->|"LSTM splits, lookups"| BE["vakya-api<br/>LSTMs + dictionary"]
    FE -->|"ByT5 splits"| BY["vakya-byt5<br/>ByT5 alone"]
    BE --> L1["LSTM, Phase I start"]
    BE --> L2["LSTM, random start"]
    BE --> DB["Dictionary"]
    BY --> B5["ByT5-small, int8"]
```

All three parts run on Vercel's free plan. Two problems had to be solved:

1. **PyTorch is too large** for a free serverless function. Both models
   were rewritten in plain NumPy (`lstm_numpy.py`, `byt5_numpy.py`) and
   checked against the originals: the LSTMs give the same output on
   100% / 99.8% of 500 test lines.
2. **ByT5 is large and slow on a CPU.** Its weights were shrunk to 8-bit
   numbers, which **loses nothing** (member F1 0.8805 against 0.8803 in the
   same check), and
   it runs as its own function so it can never slow the LSTMs down.

| Online, one verse | Time | Memory |
|---|---:|---:|
| LSTM | 0.03–0.14 s | small |
| ByT5 | about 7.5 s | 1.25 GB of 2 GB |

The free plan includes 4 hours of computing time a month, enough for
roughly 1,900 ByT5 verses, so the site starts with the fast Phase I LSTM
and ByT5 is one click away. That is a cost decision: ByT5 is still the more
accurate model. Each visitor may make 6 ByT5 requests a minute, so one
person cannot use up the month.

### Offline

On a laptop with the models downloaded, one command runs everything with
no internet: `.\start-local.ps1`. It starts all three models (on the GPU if
there is one), the dictionary and the website. Fonts and charts are bundled,
so nothing is fetched from outside; this was tested with all outside
connections blocked.

---

## 12. Quality and reproducibility

- **103 automated tests** cover the metrics, data handling, the API, the
  sandhi diff, the NumPy models (checked against PyTorch) and the website
  data export.
- **Fixed seeds** (13 for splits and the main runs). The data version is
  pinned to one DCS commit.
- **DVC** stores the large data and model files. `dvc pull` fetches them.
- **Three seeds** for the main LSTM comparison, so the Phase I effect is not
  a one-off.
- Every table above can be regenerated with the commands in
  [docs/PADACCHEDA.md §9](docs/PADACCHEDA.md#9-reproduce).

---

## 13. Honest limitations

- Scores are on DCS text, which is clean and edited. Noisy scanned text is
  likely harder, and there is no answer key to score it.
- The models see one line at a time and do not use meaning or context.
- Dictionary candidates are ranked by frequency, not by the sentence.
- ByT5 was trained once; the LSTM comparison used three seeds.
- Monier-Williams data is licensed for non-commercial use (CC BY-NC-SA 3.0).

---

## 14. Questions evaluators often ask

**Why not just use rules for sandhi?** Sandhi rules run forwards easily
(words → joined text), but going backwards is ambiguous: one joined form can
come from many word pairs. A model learns from 50,000 real examples which
split is likely.

**Why is the test fair?** Test lines come from whole texts that were never
used in training, and Phase I lines that overlap with test lines were
removed before pretraining.

**Is ByT5 better because it is a transformer?** Not necessarily. It is also
80 times larger and was pretrained on huge amounts of web text. The fair
architecture-free comparison is the two LSTMs, which differ only in the
Phase I start.

**What did Phase I contribute?** The cleaned corpus trained the language
model that gave the LSTM a better starting point (+1.8 member F1 across
three seeds). It also trained the FastText vectors for passage search.

---

## 15. Where things are

| Path | Contents |
|---|---|
| `src/padaccheda/` | All Phase II code (data, models, evaluation, dictionary, API) |
| `web/` | The Vākya website (Next.js) |
| `deploy/api/` | Scripts to put the API on Vercel |
| `tests/` | Automated tests |
| `results/padaccheda/` | Result tables and error analysis |
| `docs/PADACCHEDA.md` | Full technical report for Phase II |
| `docs/specs/` | Web app design and API contract |
