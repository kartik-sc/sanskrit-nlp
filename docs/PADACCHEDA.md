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

| System | Train pairs | Exact | CER | Word F1 | Member F1 |
|---|---:|---:|---:|---:|---:|
| Identity | – | 0.021 | 0.170 | 0.406 | 0.353 |
| LSTM, random init | 5k | 0.259 | 0.163 | 0.726 | 0.712 |
| LSTM, Phase I init | 5k | 0.261 | 0.189 | 0.713 | 0.705 |
| LSTM, random init | 50k | 0.464 | 0.126 | 0.820 | 0.819 |
| LSTM, Phase I init | 50k | 0.511 | 0.104 | 0.844 | 0.845 |
| ByT5-small | 50k | _pending_ | | | |

Source: `results/padaccheda/comparison_test.csv`.

### 5.2 Effect of Phase I pretraining

With 50,000 training pairs, initialising the encoder from the Phase I
language model raises member F1 by 2.6 points and exact match by 4.7
points, and lowers the character error rate from 12.6% to 10.4%. With
5,000 pairs it makes no difference (−0.7 F1).

The gain grows with line length (member F1, 50k models):

| Source length (chars) | Lines | Random init | Phase I init | Δ |
|---|---:|---:|---:|---:|
| 0–25 | 251 | 0.842 | 0.853 | +0.011 |
| 26–50 | 3,669 | 0.879 | 0.895 | +0.016 |
| 51–100 | 796 | 0.812 | 0.844 | +0.032 |
| > 100 | 284 | 0.610 | 0.666 | +0.056 |

This is one run per setting (seed 13); differences of about one point should
not be read as significant.

### 5.3 Errors

* **Long lines.** All LSTMs lose accuracy sharply above 100 characters. On
  3.5–5.8% of lines the output length is under half or over 1.5× the gold
  length: the decoder loses its place, then stops early or produces text
  that is not in the input. These lines dominate the character error rate,
  which is why the 5k models barely beat the identity baseline on CER
  despite a much higher F1.
* **DCS orthography.** DCS writes a nasal before a consonant as anusvara
  (`संजय`), while many printed texts use the class nasal (`सञ्जय`). The models
  learn the DCS form, which counts as a change at the character level.
* **Annotation noise.** A small number of DCS analyses are inconsistent
  (e.g. `स्यान्नरकव्यथा` analysed as `स्यन् नरक-व्यथा`).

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

## 8. Reproduce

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

# evaluation, tables and plots
python -m src.padaccheda.evaluate --system identity --name identity
python -m src.padaccheda.evaluate --system lstm --checkpoint models/padaccheda/lstm_phase1_50k.pt --name lstm_phase1_50k
python -m src.padaccheda.evaluate --system byt5 --checkpoint models/padaccheda/byt5 --name byt5
python -m src.padaccheda.report

# demo
python -m src.padaccheda.app --system byt5 --checkpoint models/padaccheda/byt5

pytest tests -q
```

## 9. Limitations

* Results are on DCS text. DCS lines are short (mean 49 characters in test),
  cleanly edited and in DCS orthography; OCR-noisy Phase I text is harder and
  has not been scored, because there is no gold segmentation for it.
* One training run per setting; no confidence intervals.
* The models see one line at a time. Sandhi across line boundaries, and
  meaning, are not modelled.
* Lemma candidates come from DCS training annotations and are ranked by
  frequency, not by context.
* Monier-Williams data is CC BY-NC-SA 3.0: the lexicon file and any
  deployment that shows its senses are for non-commercial use with
  attribution.

## 10. References

* O. Hellwig. *The Digital Corpus of Sanskrit (DCS)*, 2010–2024.
* O. Hellwig, S. Nehrdich. Sanskrit Word Segmentation Using Character-level
  Recurrent and Convolutional Neural Networks. EMNLP 2018.
* L. Xue et al. ByT5: Towards a Token-Free Future with Pre-trained
  Byte-to-Byte Models. TACL 2022.
* M.-T. Luong, H. Pham, C. Manning. Effective Approaches to Attention-based
  Neural Machine Translation. EMNLP 2015.
* M. Monier-Williams. *A Sanskrit-English Dictionary*, 1899. Cologne Digital
  Sanskrit Dictionaries, https://www.sanskrit-lexicon.uni-koeln.de/.
