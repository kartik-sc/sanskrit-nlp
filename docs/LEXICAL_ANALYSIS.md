# Sanskrit Lexical Analysis: Results & Metrics

Track: **Member 2 — Lexical Analysis (Aadhya)**  
Branch: `feat/lexical-analysis` (merged to `main`)

---

## 1. Objective and Scope

This report documents the complete Phase 1 lexical analysis results for the 1M-token Sanskrit corpus (AI4Bharat Sangraha, `verified/san`, 1,971 documents). All analyses follow the project baseline contract (UTF-8, LF line endings, whitespace tokenization via Python `str.split()`) and compare three corpus versions:

1. **Raw Interim Corpus**: `data/interim/working_1m.txt`
2. **Cleaned Corpus V1 (Strict Devanagari)**: `data/processed/clean_corpus.txt`
3. **Cleaned Corpus V2 (Vedic Accent & Punctuation Recovery)**: `data/processed/clean_corpus_v2.txt`

This covers Phase 1 Requirements 3–7: type-token analysis, decreasing word-frequency tables, vocabulary coverage at 10%/25%/50%/75%/90%/95%/99%, Zipf's law analysis and plots, raw-versus-cleaned comparative evaluation, and scientific inferences.

---

## 2. Core Type-Token & Zipfian Metrics

| Metric | Raw Corpus | Cleaned V1 | Cleaned V2 | Δ (V2 vs V1) | Δ (V2 vs Raw) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Tokens ($N$)** | 1,000,256 | 793,768 | 803,139 | +9,371 (+1.18%) | -197,117 (-19.71%) |
| **Unique Types ($V$)** | 436,105 | 392,955 | 398,164 | +5,209 (+1.33%) | -37,941 (-8.70%) |
| **Type-Token Ratio ($\text{TTR} = V/N$)** | 0.4360 (**43.60%**) | 0.4951 (**49.51%**) | 0.4958 (**49.58%**) | +0.07 pp | +5.98 pp |
| **Hapax Legomena ($V_1$, $f=1$)** | 375,452 | 336,431 | 340,964 | +4,533 (+1.35%) | -34,488 (-9.19%) |
| **Hapax % of Vocabulary ($V_1/V$)** | 86.09% | 85.62% | **85.63%** | +0.01 pp | -0.46 pp |
| **Hapax % of Tokens ($V_1/N$)** | 37.54% | 42.38% | **42.45%** | +0.07 pp | +4.91 pp |
| **Dis Legomena ($V_2$, $f=2$)** | 30,510 | 28,347 | 28,707 | +360 (+1.27%) | -1,803 (-5.91%) |
| **Dis % of Vocabulary ($V_2/V$)** | 7.00% | 7.21% | **7.21%** | 0.00 pp | +0.21 pp |
| **Hapax + Dis % of Vocab ($(V_1+V_2)/V$)** | 93.09% | 92.83% | **92.84%** | +0.01 pp | -0.25 pp |
| **Zipf Slope ($\beta = -s$)** | -0.4543 | -0.4626 | **-0.4622** | +0.0004 | -0.0079 |
| **Zipf Exponent ($s$)** | 0.4543 | 0.4626 | **0.4622** | -0.0004 | +0.0079 |
| **Zipf Intercept ($\log_{10} C$)** | 2.4397 | 2.4648 | **2.4648** | 0.0000 | +0.0251 |
| **Zipf Fit ($R^2$)** | 0.7375 | 0.7474 | **0.7471** | -0.0003 | +0.0096 |

*Source*: `results/metrics/lexical_analysis.json`, `results/tables/corpus_comparison.csv`.

---

## 3. Vocabulary Coverage Analysis

### 3.1 Required Thresholds (10% to 99%)

Number of most-frequent unique types ($k_\tau$) required to accumulate at least $\tau$ of all running tokens:

| Target ($\tau$) | Raw Types ($k$) | Raw % of Vocab | Raw Actual Cov | V1 Types ($k$) | V1 % of Vocab | V1 Actual Cov | V2 Types ($k$) | V2 % of Vocab | V2 Actual Cov |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10%** | 2 | 0.0005% | 11.18% | 25 | 0.0064% | 10.11% | **25** | 0.0063% | 10.03% |
| **25%** | 90 | 0.0206% | 25.01% | 797 | 0.2028% | 25.01% | **816** | 0.2049% | 25.00% |
| **50%** | 12,416 | 2.8470% | 50.00% | 26,924 | 6.8517% | 50.00% | **27,430** | 6.8891% | 50.00% |
| **75%** | 186,041 | 42.6597% | 75.00% | 194,513 | 49.5001% | 75.00% | **197,380** | 49.5725% | 75.00% |
| **90%** | 336,080 | 77.0640% | 90.00% | 313,579 | 79.8002% | 90.00% | **317,851** | 79.8292% | 90.00% |
| **95%** | 386,093 | 88.5321% | 95.00% | 353,267 | 89.9001% | 95.00% | **358,008** | 89.9147% | 95.00% |
| **99%** | 426,103 | 97.7065% | 99.00% | 385,018 | 97.9802% | 99.00% | **390,133** | 97.9830% | 99.00% |

*Source*: `results/metrics/lexical_analysis.json`, `results/tables/vocabulary_coverage.csv`.

### 3.2 Cumulative Token Coverage at Fixed Top-$K$ Ranks

| Top-$K$ Types | Raw Tokens Covered | Raw % | Cleaned V1 Tokens | V1 % | Cleaned V2 Tokens | V2 % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 1** | 88,319 | 8.83% | 13,605 | 1.71% | 13,630 | 1.70% |
| **Top 3** | 125,035 | 12.50% | 36,336 | 4.58% | 36,420 | 4.53% |
| **Top 10** | 170,964 | 17.09% | 58,818 | 7.41% | 58,967 | 7.34% |
| **Top 20** | 194,533 | 19.45% | 74,925 | 9.44% | 75,126 | 9.35% |
| **Top 50** | 226,724 | 22.67% | 100,139 | 12.62% | 100,477 | 12.51% |
| **Top 100** | 254,351 | 25.43% | 122,070 | 15.38% | 122,568 | 15.26% |
| **Top 1,000** | 353,896 | 35.38% | 208,369 | 26.25% | 209,750 | 26.12% |
| **Top 5,000** | 442,393 | 44.23% | 291,114 | 36.67% | 293,412 | 36.53% |
| **Top 10,000** | 486,019 | 48.59% | 331,910 | 41.81% | 334,612 | 41.66% |

---

## 4. Frequency Spectrum Breakdown

Distribution of vocabulary types and running tokens across frequency tiers:

| Frequency Tier | Raw Types (% Vocab) | Raw Tokens (% Corpus) | V1 Types (% Vocab) | V1 Tokens (% Corpus) | V2 Types (% Vocab) | V2 Tokens (% Corpus) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$f = 1$ (Hapax)** | 375,452 (86.09%) | 375,452 (37.54%) | 336,431 (85.62%) | 336,431 (42.38%) | 340,964 (85.63%) | 340,964 (42.45%) |
| **$f = 2$ (Dis)** | 30,510 (7.00%) | 61,020 (6.10%) | 28,347 (7.21%) | 56,694 (7.14%) | 28,707 (7.21%) | 57,414 (7.15%) |
| **$3 \le f \le 10$** | 24,271 (5.57%) | 111,496 (11.15%) | 22,686 (5.77%) | 104,128 (13.12%) | 22,945 (5.76%) | 105,314 (13.11%) |
| **$11 \le f \le 100$** | 5,439 (1.25%) | 137,016 (13.70%) | 5,114 (1.30%) | 128,006 (16.13%) | 5,169 (1.30%) | 129,804 (16.16%) |
| **$f > 100$** | 433 (0.10%) | 315,272 (31.52%) | 377 (0.10%) | 168,509 (21.23%) | 379 (0.10%) | 169,643 (21.12%) |
| **Total** | **436,105 (100%)** | **1,000,256 (100%)** | **392,955 (100%)** | **793,768 (100%)** | **398,164 (100%)** | **803,139 (100%)** |

---

## 5. Word-Frequency Rankings (Top 25)

### 5.1 Cleaned V2 vs. Cleaned V1 vs. Raw

| V2 Rank | Word | V2 Freq | V2 % | V1 Rank | V1 Freq | Raw Rank | Raw Freq |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | इति | 13,630 | 1.6971% | 1 | 13,605 | 3 | 13,181 |
| **2** | न | 11,896 | 1.4812% | 2 | 11,860 | 4 | 11,488 |
| **3** | च | 10,894 | 1.3564% | 3 | 10,871 | 5 | 10,472 |
| **4** | वा | 4,284 | 0.5334% | 4 | 4,276 | 7 | 3,964 |
| **5** | तु | 3,862 | 0.4809% | 5 | 3,856 | 9 | 3,808 |
| **6** | एव | 3,230 | 0.4022% | 6 | 3,227 | 10 | 3,077 |
| **7** | तथा | 3,130 | 0.3897% | 7 | 3,125 | 11 | 3,046 |
| **8** | स | 3,079 | 0.3834% | 8 | 3,059 | 12 | 2,951 |
| **9** | हि | 2,562 | 0.3190% | 9 | 2,548 | 15 | 2,493 |
| **10** | तत्र | 2,400 | 0.2988% | 10 | 2,391 | 16 | 2,347 |
| **11** | भवति | 2,235 | 0.2783% | 11 | 2,231 | 18 | 1,859 |
| **12** | एवं | 2,162 | 0.2692% | 12 | 2,158 | 17 | 2,137 |
| **13** | यथा | 1,783 | 0.2220% | 13 | 1,764 | 21 | 1,665 |
| **14** | तस्य | 1,740 | 0.2166% | 14 | 1,735 | 19 | 1,695 |
| **15** | ते | 1,657 | 0.2063% | 15 | 1,652 | 23 | 1,591 |
| **16** | भावः | 1,557 | 0.1939% | 16 | 1,554 | 24 | 1,478 |
| **17** | स्यात् | 1,315 | 0.1637% | 17 | 1,311 | 31 | 1,102 |
| **18** | किं | 1,304 | 0.1624% | 18 | 1,302 | 27 | 1,270 |
| **19** | अथ | 1,216 | 0.1514% | 19 | 1,211 | 30 | 1,151 |
| **20** | तेन | 1,190 | 0.1482% | 20 | 1,189 | 29 | 1,163 |
| **21** | ननु | 1,107 | 0.1378% | 21 | 1,104 | 33 | 1,059 |
| **22** | ति | 1,104 | 0.1375% | 24 | 1,056 | 41 | 898 |
| **23** | यदि | 1,104 | 0.1375% | 22 | 1,101 | 34 | 1,056 |
| **24** | के | 1,076 | 0.1340% | 23 | 1,075 | 35 | 1,055 |
| **25** | व | 1,018 | 0.1268% | 25 | 1,011 | 36 | 979 |

*Source*: `results/tables/top50_words_comparison.csv`, `results/tables/frequency_top500_cleaned_v2.csv`.

### 5.2 Top Noise Tokens Removed from Raw

In the Raw corpus (`results/tables/frequency_top500_raw.csv`), 6 of the top 20 ranks were punctuation marks rather than words:

| Raw Rank | Token | Raw Frequency | Raw % | Category |
| :---: | :---: | :---: | :---: | :--- |
| **1** | `।` | 88,319 | 8.8296% | Single danda |
| **2** | `॥` | 23,535 | 2.3529% | Double danda |
| **6** | `-` | 9,269 | 0.9267% | Hyphen / dash |
| **8** | `।।` | 3,851 | 0.3850% | Two single dandas |
| **13** | `)` | 2,766 | 0.2765% | Closing parenthesis |
| **14** | `(` | 2,583 | 0.2582% | Opening parenthesis |
| **20** | `?` | 1,692 | 0.1692% | Question mark |

---

## 6. Raw vs. V1 vs. V2 Comparative Findings

### 6.1 Effect of Cleaning (Raw → Cleaned V1 & V2)
1. **Elimination of Head Distortion**: In Raw, punctuation accounted for **11.18%** of all tokens in just the top 2 ranks (`।` and `॥`), creating the false appearance that 2 types cover 10% of the corpus and 12,416 types cover 50%. After cleaning (V2), 10% coverage requires **25 types** and 50% requires **27,430 types**.
2. **TTR Increase (+5.98 pp)**: Removing high-frequency punctuation and numeric/Latin tokens reduced total token volume by 19.71% ($1,000,256 \to 803,139$) while reducing unique types by only 8.70% ($436,105 \to 398,164$), raising TTR from **43.60%** to **49.58%**.
3. **High-Frequency Bucket Shrinkage**: In Raw, types with $f > 100$ accounted for **31.52%** of all tokens (315,272 tokens); in Cleaned V2 they drop to **21.12%** (169,643 tokens), confirming that raw high-frequency mass was heavily inflated by punctuation and formatting tokens.

### 6.2 Vocabulary & Token Recovery (Cleaned V1 → Cleaned V2)
- Cleaned V2 preserves **100% of Cleaned V1's 392,955 types** (0 types lost) and adds **5,209 new unique types**.
- The **+9,371 token** gain in V2 decomposes cleanly into:
  - **+5,521 tokens** from the **5,209** newly recovered types (e.g., Vedic accented forms such as `स्वाहा॑` [38], `इति॑` [14], `ते॒` [13], `स॒वि॒ता` [7], `स्वाहा॒` [7], and split compound components like `साध्यतावच्छेदकसम्बन्धावच्छिन्न` [4]).
  - **+3,850 tokens** recovered into already existing V1 types (e.g., `न` +36, `इति` +25, `च` +23, `स` +20, `यथा` +19) when hyphenated/punctuation-joined tokens were split into valid Devanagari words.
- **Residual Apparatus Artifact Observation**: High-frequency short forms such as `ति` (rank 22, freq 1,104) and `व` (rank 25, freq 1,018) as well as `है` (rank 36, freq 818) indicate the presence of manuscript apparatus sigla/abbreviations and occasional Hindi/editorial tokens remaining in the Devanagari-filtered corpus.

---

## 7. Scientific Observations & Linguistic Inferences

1. **Extreme Lexical Diversity (TTR = 49.58%)**: Nearly 1 in every 2 tokens in the 803K-token cleaned corpus is a distinct surface word form. Sanskrit's rich inflectional morphology (*vibhakti* nominal declensions, *lakāra* verbal paradigms, and *upasarga* derivations) distributes semantic concepts across dozens of distinct surface forms per lemma.
2. **Super-Heavy Tail & Compounding (*Samāsa*)**: **85.63%** of all unique types occur only once (*hapax legomena*), and **92.84%** occur at most twice. Productive Sanskrit nominal compounding (*samāsa*) concatenates stems without whitespace, continuously generating unique surface forms in the long tail.
3. **Deviation from Canonical Zipf's Law ($s = 0.4622$, $R^2 = 0.7471$)**: Canonical Zipfian corpora typically exhibit $s \approx 1.0$. Sanskrit shows a much flatter log-log slope ($s \approx 0.46$) due to two complementary forces:
   - **Low head concentration**: Rank-1 `इति` makes up only **1.70%** of tokens (Top 10 combined = **7.34%**).
   - **Slow tail decay**: Inflectional variants and unsplit compounds keep mid- and low-rank frequencies elevated relative to a $1/r$ decay.
4. **Severe Coverage Resistance**: Reaching 50% coverage requires **27,430 types** (6.89% of vocabulary), 90% requires **317,851 types** (79.83%), and 95% requires **358,008 types** (89.91%). The top 1,000 types cover just **26.12%** of tokens. Consequently, Phase 2 word embeddings and language models cannot rely on whitespace word-level vocabularies and will require subword tokenization (BPE/Unigram) or *sandhi*/compound segmentation.

---

## 8. Limitations

- **No Sandhi Splitting or Lemmatization**: Counts reflect surface whitespace tokens; identical lemmas in different *vibhakti* or *sandhi* fusions are counted as separate types.
- **Script-Based Filtering Artifacts**: Devanagari membership does not exclude non-Sanskrit Devanagari text (e.g., occasional Hindi tokens such as `है` or `से`) or single-letter critical-apparatus sigla (`व`, `ति`).
- **Sequential Sampling**: Corpus composition (predominantly PDF-derived commentary/philosophical prose and verse) reflects the sequential prefix of `ai4bharat/sangraha` rather than a stratified sample across all Sanskrit genres.

---

## 9. Deliverables & Reproducibility

### Scripts & Tests
- `src/analysis/lexical_analyzer.py` — Streaming type-token, coverage, Zipf regression, CSV/JSON exporter, and plotting CLI
- `src/analysis/export_full_frequencies.py` — Full-vocabulary ranked CSV exporter
- `tests/test_lexical_analysis.py` — Unit tests (`pytest tests/test_lexical_analysis.py -v`, 5/5 passing)

### Generated Outputs
- **Metrics JSON**: `results/metrics/lexical_analysis.json`
- **Summary & Coverage Tables**:
  - `results/tables/corpus_comparison.csv`
  - `results/tables/vocabulary_coverage.csv`
  - `results/tables/top50_words_comparison.csv`
- **Frequency Tables**:
  - `results/tables/frequency_top500_raw.csv`, `frequency_top500_cleaned_v1.csv`, `frequency_top500_cleaned_v2.csv`
  - `results/tables/frequency_full_raw.csv`, `frequency_full_cleaned_v1.csv`, `frequency_full_cleaned_v2.csv`
- **Plots**:
  - `results/plots/zipfs_law.png`
  - `results/plots/vocabulary_coverage.png`
  - `results/plots/top_words_comparison.png`

### Reproduce
```bash
python src/analysis/lexical_analyzer.py \
  --raw data/interim/working_1m.txt \
  --v1 data/processed/clean_corpus.txt \
  --v2 data/processed/clean_corpus_v2.txt \
  --metrics-out results/metrics/lexical_analysis.json \
  --tables-dir results/tables \
  --plots-dir results/plots

python -m pytest tests/test_lexical_analysis.py -v
```
