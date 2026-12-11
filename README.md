# Sanskrit NLP

A reproducible computational corpus analysis project
for Sanskrit natural language processing.

## Phase 1
- Corpus acquisition and preprocessing
- Type-token and frequency analysis
- Vocabulary coverage analysis
- Sentence segmentation
- Word and sentence length analysis
- Comparative linguistic experiments

## Phase 2: Padaccheda
Neural word segmentation (sandhi and compound splitting) with dictionary
lookup. See [docs/PADACCHEDA.md](docs/PADACCHEDA.md).
- Supervised pairs from the Digital Corpus of Sanskrit, split by work
- Character LSTM encoder-decoder, with and without initialisation from a
  language model pretrained on the Phase I corpus
- Fine-tuned ByT5-small
- Form → lemma → gloss lookup (DCS, Monier-Williams) and a Gradio reading assistant

```bash
pip install -r requirements-phase2.txt   # after installing PyTorch for your CUDA
dvc pull
python -m src.padaccheda.app --system byt5 --checkpoint models/padaccheda/byt5
```

## Data
Language: Sanskrit
Script: Devanagari
Encoding: UTF-8
Primary source: AI4Bharat Sangraha

## Stack
Python, Git, DVC, DagsHub

## Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
dvc pull
