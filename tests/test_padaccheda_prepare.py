"""Tests for Phase I LM text preparation and length batching."""
from src.padaccheda.prepare_lm import clean_for_lm, leaks
from src.padaccheda.text import dedup_key
from src.padaccheda.utils import length_batches
from src.padaccheda.vocab import CharVocab

VOCAB = CharVocab.build(["रामोऽपि वनं गच्छति अग्निमीळे"], min_count=1)


def test_clean_for_lm_maps_line_into_splitter_domain():
    assert clean_for_lm("रामो ऽपि वनं गच्छति ॥ १२ ॥", VOCAB) == "रामोऽपि वनं गच्छति"
    assert clean_for_lm("अ॒ग्निमी॑ळे", VOCAB) == "अग्निमीळे"   # Vedic accents removed


def test_leak_detection_checks_half_verses():
    keys = {dedup_key("रामोऽपि वनं गच्छति")}
    assert leaks("रामोऽपि वनं गच्छति । सीता अपि ॥", keys)
    assert leaks("रामो ऽपि वनं गच्छति", keys)
    assert not leaks("सीता गच्छति ।", keys)


def test_length_batches_cover_every_index_once():
    lengths = [5, 1, 9, 3, 7, 2, 8, 4, 6, 10]
    batches = list(length_batches(lengths, batch_size=3, seed=1, pool=2))
    assert sorted(i for b in batches for i in b) == list(range(10))
    assert batches == list(length_batches(lengths, batch_size=3, seed=1, pool=2))
