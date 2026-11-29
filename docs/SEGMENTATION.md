# Sentence Segmentation and Length Analysis

Branch: `feat/segmentation` (Member B)

## 1. Overview

This part of the project splits the Sanskrit corpus into sentences, measures sentence and word lengths, and checks how reliable the splitting is. Segmentation uses `data/processed/normalized_corpus.jsonl`, which keeps punctuation and document boundaries. Word lengths use `data/processed/clean_corpus_v2.txt` (Cleaned V2: 803,139 tokens, 398,164 types).

Sentence length is measured in **whitespace tokens** (`str.split()`), the project baseline. A letters-only word count is reported next to it.

## 2. Scripts and outputs

All scripts run from the repo root with `python -m src.segmentation.<name>`.

| Script | Purpose | Main outputs |
|---|---|---|
| `compare_segmentation_modes` | Runs the segmenter under 4 settings (keep/join lines, with/without splitting on `.`) to guide the settings choice | `results/tables/segmentation_mode_comparison.csv` |
| `segment_sentences` | Sentence segmentation | `data/processed/sentences.txt`, `sentences.jsonl` (with doc ids), `results/metrics/segmentation.json` |
| `length_analysis` | Word and sentence length statistics, tables and plots | `results/tables/*.csv`, `results/plots/*.png`, `results/metrics/length_analysis.json` |
| `word_length_comparison` | Compares two word-length measures (code points vs aksharas) | `results/metrics/word_length_comparison.json`, tables, plots |
| `error_analysis` | Automatic red-flag counts plus a random 200-sentence sample for manual labelling | `results/metrics/segmentation_error_flags.json`, `results/tables/segmentation_sample_for_labeling.csv` |

Tests: `pytest tests -q` (`tests/test_segmentation.py`, 20 unit tests on small invented strings covering the splitting rules, the akshara counter and the error flags).

Final segmentation run used: `--line-mode join` (default), period splitting off.

## 3. Segmentation rules

1. A danda (।) or double danda (॥) ends a sentence, half-verse or verse. A run such as `।।` is one boundary.
2. A verse number after a danda (for example `॥ १.२ ॥` or `। 12 ।`) stays attached to the verse it closes.
3. `?` and `!` end a sentence only when followed by whitespace, a closing quote/bracket or end of line.
4. `.` does **not** split by default (`--split-on-period` enables it). In this corpus it is often an abbreviation or OCR noise.
5. Closing quotes and brackets directly after a terminator stay with the sentence they close.
6. A fragment with no letters (only punctuation or digits) is merged into the previous sentence.
7. Terminators are kept at the end of each sentence; nothing is deleted.
8. Newlines: `join` merges the lines of one paragraph and splits only at terminators or blank lines. `keep` treats every newline as a boundary.

## 4. Line handling experiment

PDF-derived text carries hard line breaks, and a printed line is not necessarily a sentence. Four settings were compared on `normalized_corpus.jsonl`:

| Setting | Sentences | Mean tokens | Median | Max tokens | ≤ 2 tokens | > 100 tokens | End in terminator |
|---|---|---|---|---|---|---|---|
| keep | 129,482 | 7.74 | 6 | 341 | 11.82% | 0.14% | 92.12% |
| **join** | **120,508** | **8.31** | **6** | **1,333** | **9.68%** | **0.24%** | **99.04%** |
| keep + period | 135,954 | 7.37 | 6 | 232 | 14.07% | 0.09% | 93.21% |
| join + period | 127,396 | 7.86 | 6 | 735 | 11.45% | 0.15% | 99.18% |

Findings:

- About 8% of `keep` sentences end without a terminator, so they were cut at a line break. Under `join` this falls to about 1%. `join` also produces about 7% fewer sentences (roughly 9,000), which means many line breaks fall inside sentences.
- The cost of `join` is longer worst cases: the longest sentence grows from 341 to 1,333 tokens and sentences over 100 tokens rise from 0.14% to 0.24%. These are missed boundaries, for example a heading with no danda merged into the next verse, or badly OCR'd text with no punctuation (section 8).
- Splitting on `.` shortens the longest sentence (1,333 to 735) but raises the share of tiny sentences (9.68% to 11.45%). The extra splits probably come from abbreviations in the footnote apparatus (such as `प.` and `व.`), though this has not been verified. Period splitting was left off.
- The corpus has few headings and few line-end hyphens (checked by inspection), which supports `join`.

Decision: `join`, period splitting off.

## 5. Sentence length results

Segmented corpus: **120,508 sentences** (`join`).

| Measure | Mean | Median | Mode | Std | p95 | p99 | Max |
|---|---|---|---|---|---|---|---|
| Whitespace tokens | 8.31 | 6 | 5 | 13.17 | 20 | 45 | 1,333 |
| Letters-only words | 6.71 | 5 | 4 | 11.21 | 18 | 39 | 1,072 |

- Whitespace tokens exceed letters-only words by about 1.6 per sentence on average. The extra tokens are dandas, verse numbers and footnote numbers that are not words.
- The distribution is right-skewed (mean above median) with a heavy tail. Most sentences are short: half have 6 tokens or fewer, and 95% have 20 or fewer. A few extremely long "sentences" are segmentation or OCR failures, not real sentences. The log-log plot (`_sentence_length_words_log.png`) shows this tail.
- 9.68% of sentences (11,661) have 2 tokens or fewer. Because the danda counts as a token, these are essentially single-word sentences. The first examples in the flag report are chapter headings with a danda (`अथाष्टमस्तरङ्गः ।`) and one-word entries in a list (`ब्रह्महा ।`, `भ्रूणहा ।`, `वृत्रहा ।`). Many of these are therefore legitimate, not over-splits. The examples are the first five in file order, not a random sample, so the real mix is unknown until the manual labelling is done.

## 6. Word length results

Measured on all 803,139 tokens of `clean_corpus_v2.txt`.

| Measure | Mean | Median | Mode | Std | p95 | p99 | Min | Max |
|---|---|---|---|---|---|---|---|---|
| Code points | 8.58 | 7 | 6 | 6.78 | 21 | 34 | 1 | 229 |
| Aksharas | 4.11 | 3 | 2 | 3.06 | 10 | 16 | 0 | 99 |

Code points count Unicode characters, including vowel signs, accents and virama. Aksharas approximate orthographic syllables, where a conjunct such as क्ष counts as one unit.

### Comparison of the two measures (`word_length_comparison`)

| Criterion | Code points | Aksharas |
|---|---|---|
| Distinct values (types) | 119 | 64 |
| Entropy of type distribution (bits) | 4.57 | 3.42 |
| Spearman with log frequency, all types | −0.314 | −0.329 |
| Spearman with log frequency, types with frequency ≥ 5 (14,268 types) | −0.193 | −0.224 |

- **Agreement.** The two measures rank words very similarly (Spearman 0.907 over types), with roughly 2 code points per akshara. For most analyses the choice matters at the margins only.
- **Brevity law.** Both correlations are negative, so frequent words are shorter, as expected in natural language. Aksharas show a slightly stronger relationship in both rows. The difference is small.
- **Resolution.** Code points have more distinct values and higher entropy, but that mostly reflects a finer scale and a noisy long tail (up to 229), not better information. Aksharas are coarser but linguistically meaningful.
- **Accent inflation.** Accented words have a slightly larger code-point minus akshara gap than unaccented words (7.10 vs 6.49, a difference of about 0.6). This is weak evidence of inflation, since accented words may also simply be longer words with more marks.
- **Types vs tokens.** Frequent words are short: token-level lengths peak at about 4 to 6 code points, while type-level lengths peak near 8. Rare words are long. The last bar of each histogram (30 code points, 20 aksharas) means "that value or more", not a real peak.

Summary: aksharas fit the data marginally better on the brevity check and are easier to interpret linguistically. Code points are simpler and give nearly the same ranking. Both are reported; neither is dropped.

## 7. Observations about the corpus

1. **Footnote apparatus.** Parts of the corpus come from a scanned critical edition. Lines such as `१ व. शब्द निष्ठा० ।` are manuscript variant readings: the number is the footnote index, `व.` and `प.` are manuscript sigla, and `०` marks an omitted part. They are already separate lines in the input, so they appear as sentences beginning with numbers. **3,793 sentences (3.15%) start with a digit.** This is a source-level effect, not a segmenter error. Verse numbers (`॥ १ ॥`) are handled correctly and stay with their verse. In some places a whole block of footnotes is merged into one sentence (for example flagged line 324, a run of numbered notes separated by full stops), because footnote blocks use `.` instead of a danda and period splitting is off.
2. **Headings merged under `join`.** A heading with no danda can be glued onto the following verse (for example a chapter title joined to the next verse). This is the known cost of `join` and contributes to the long tail.
3. **OCR glue.** Some tokens are two words stuck together (for example `लक्षयतिभेदे`). These inflate word-length maxima (229 code points, 99 aksharas) and affect p99.
4. **Zero-akshara tokens are negligible.** Only 3 types have zero aksharas, all made of avagraha signs alone: `ऽ` (12 occurrences), `ऽऽ` (3) and `ऽऽऽ` (1), 16 tokens in total out of 803,139. They look like metrical notation rather than words. They explain the minimum of 0 and the odd point at 0 aksharas in the brevity-law plot, and they do not affect the statistics in a meaningful way.
5. **Non-Sanskrit lines.** 1.35% of sentences contain Latin characters. Some are scanner or archive text unrelated to the book (for example `Rarest Archiver`, `SIRIAM RMC 10 ÁzIsIBATUN 201`); others are Latin letters inside otherwise normal sentences (OCR errors or stray letters).

## 8. Error analysis

### Automatic flags (all 120,508 sentences)

| Flag | Count | Rate | What it means |
|---|---|---|---|
| `has_digits` | 23,368 | 19.39% | Mostly verse numbers (`॥ १ ॥`), so largely benign |
| `very_short` (≤ 2 tokens) | 11,661 | 9.68% | Single-word sentences: headings, list entries, possible fragments |
| `starts_with_punct` | 7,076 | 5.87% | Opening quotes (`"`, `'`), `*` and other stray marks at the start |
| `has_latin` | 1,627 | 1.35% | OCR noise, scanner text, stray letters |
| `no_terminator` | 1,158 | 0.96% | No danda, `?` or `!` at the end: tails of documents, footnote blocks, merged text |
| `multiple_dandas_inside` | 969 | 0.80% | See the note below |
| `very_long` (> 100 tokens) | 286 | 0.24% | Missed boundaries, mostly bad OCR |
| `starts_with_number` | 3793 | 3.15% | Segmented sentences that start with numbers |

Note on `multiple_dandas_inside`: the first version of this flag counted every danda character, so the correct `।। १० ।।` (a verse number between two double-danda written as two single dandas) was flagged by mistake. The example lines in this run (`प्रकृतिनियमे प्रत्ययाऽनियमः ।। १० ।।` and similar) are correctly segmented. The flag has since been corrected to count runs of dandas after collapsing the verse-number pattern, and a `starts_with_number` flag was added.

What the examples show:

- **`very_long`.** The first examples (lines 1072 to 1076) are five consecutive lines of heavily OCR-damaged text, apparently from the Mahabharata (Drona Parva): words are run together, many characters are wrong, and there are almost no dandas. This is an OCR-quality problem in one region of the corpus, not a rule failure. These lines are very likely behind the 1,333-token maximum.
- **`no_terminator`.** Includes a footnote block merged into one sentence (line 324), a sentence with a footnote fragment attached (line 114) and the non-Sanskrit line `Rarest Archiver`. Note that the example text is cut at 200 characters in the report, so the visible end of a long sentence is not its real end (lines 139 and 324 appear cut mid-word for this reason).
- **`starts_with_punct`.** A mix of legitimate opening quotation marks and stray marks (`*`).
- **`has_latin`.** Scanner text and OCR leftovers (see observation 5).

These flags are heuristics: a flagged sentence can be correct, and an unflagged one can be wrong. The examples are the first five per flag in file order, not random samples.

Distribution of very long sentences across documents. The 286 sentences over 100 tokens come from many different documents, not from a few bad files. The most affected document has 20 of them (7% of the total), and the ten most affected documents together account for 73 (about 26%). The remaining 213 or so are spread over other documents, with at most 4 per document. This means the problem is general: long stretches without a danda, headings or footnote blocks merged under join, and OCR-damaged passages occur throughout the corpus. Removing a handful of documents would not fix it. A handful of documents with the heaviest damage (such as the one with 20) could be inspected individually if cleaner sentence statistics are needed.

### Manual evaluation

A random sample of 200 sentences (seed 42) is in `results/tables/segmentation_sample_for_labeling.csv` with an empty `label` column (ok / over_split / under_split / noise). **Pending:** to be labelled by the team. Boundary accuracy will be reported from those labels, not from the automatic flags.

## 9. Limitations

- A danda is a strong but imperfect cue. Verse half-lines end in `।` but are not complete sentences, so verses are split into pieces (over-splitting).
- Prose, headings, footnote blocks and OCR-damaged text often lack a danda, so some sentences are merged (under-splitting). The maximum of 1,333 tokens is an example.
- OCR may turn `।` into other characters, causing missed or false boundaries.
- Footnote and apparatus lines (3.15% of sentences start with a digit) and non-Sanskrit scanner lines are kept as "sentences". Removing them is a corpus-cleaning decision.
- `.` is not used for splitting, so sentences ended by a period are missed.
- The akshara counter is a regex approximation, not a full syllabifier.
- Sandhi splitting and morphological analysis are out of scope.

## 10. Reproduce

```bash
git checkout feat/segmentation
dvc pull
pytest tests -q
python -m src.segmentation.compare_segmentation_modes
python -m src.segmentation.segment_sentences --line-mode join --overwrite
python -m src.segmentation.length_analysis
python -m src.segmentation.word_length_comparison
python -m src.segmentation.error_analysis
```

New data (`sentences.txt`, `sentences.jsonl`) is versioned with DVC (`dvc add` then `dvc push`); only the `.dvc` pointers are committed to git.
