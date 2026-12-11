"""Tests for the Padaccheda segmentation metrics."""
from src.padaccheda.metrics import Tally, edit_distance, lcs_length

GOLD = "जाह्नवी-फेन-लेखा इव यद्-मूर्धनि"


def test_perfect_prediction():
    t = Tally()
    t.add(GOLD, GOLD)
    s = t.scores()
    assert s["exact_match"] == 1.0 and s["char_error_rate"] == 0.0
    assert s["words"]["f1"] == 1.0 and s["members"]["f1"] == 1.0


def test_unsplit_compound_counts_at_member_level_only():
    t = Tally()
    t.add(GOLD, "जाह्नवीफेनलेखा इव यद्-मूर्धनि")
    s = t.scores()
    assert s["exact_match"] == 0.0
    assert s["words"] == {"precision": 0.6667, "recall": 0.6667, "f1": 0.6667}
    # members: gold has 6, prediction has 4, of which 3 match (इव यद् मूर्धनि)
    assert s["members"]["precision"] == 0.75 and s["members"]["recall"] == 0.5


def test_normalisation_ignores_extra_whitespace():
    t = Tally()
    t.add("रामः  अपि", " रामः अपि ")
    assert t.scores()["exact_match"] == 1.0


def test_order_matters_for_word_matches():
    assert lcs_length(["a", "b", "c"], ["c", "b", "a"]) == 1
    assert lcs_length(["a", "b", "c"], ["a", "x", "c"]) == 2


def test_edit_distance():
    assert edit_distance("रामोऽपि", "रामः अपि") == 3
    assert edit_distance("", "abc") == 3
