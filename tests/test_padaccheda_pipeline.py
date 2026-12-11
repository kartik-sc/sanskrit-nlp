"""Tests for the inference pipeline, using a fake splitter."""
from src.padaccheda.pipeline import Padaccheda, chunks, normalize_input

SPLITS = {"रामोऽपि वनं गच्छति": "रामः अपि वनम् गच्छति", "सीतापतिः": "सीता-पतिः"}


def fake_splitter(lines):
    return [SPLITS.get(line, line) for line in lines]


def test_normalize_input_handles_iast_accents_and_avagraha():
    assert normalize_input("rāmo 'pi") == "रामोऽपि"
    assert normalize_input("अ॒ग्निमी॑ळे   पु॒रोहि॑तं") == "अग्निमीळे पुरोहितं"


def test_punctuation_and_verse_numbers_pass_through():
    pipe = Padaccheda(fake_splitter)
    assert pipe.split("रामोऽपि वनं गच्छति । सीतापतिः ॥ १ ॥") == "रामः अपि वनम् गच्छति । सीता-पतिः ॥ १ ॥"


def test_words_include_compound_members():
    assert Padaccheda(fake_splitter).words("सीतापतिः ।") == ["सीता", "पतिः"]


def test_long_runs_are_chunked_at_spaces():
    run = " ".join(["राम"] * 100)                       # 399 characters
    parts = chunks(run, size=50)
    assert " ".join(parts) == run and all(len(p) <= 50 for p in parts)
    assert chunks("क" * 60, size=50) == ["क" * 60]      # one long word stays whole
