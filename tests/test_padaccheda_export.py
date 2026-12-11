"""Tests for the error analysis and the web export."""
import pytest

from src.padaccheda.analysis import case_of, error_breakdown, error_class
from src.padaccheda.export_web import build


@pytest.mark.parametrize("gold, pred, expected", [
    ("राम-बाणः च", "राम-बाणः च", None),
    ("राम-बाणः च", "राम बाणः च", "hyphen_vs_space"),
    ("राम-बाणः च", "रामबाणः च", "boundary"),
    ("कर्मणि एव", "कर्मण्य् एव", "letters"),
])
def test_error_class(gold, pred, expected):
    assert error_class(gold, pred) == expected


def test_error_breakdown_counts_each_wrong_line_once():
    records = [{"target": "क ख", "prediction": p} for p in ("क ख", "क-ख", "कख", "ग")]
    assert error_breakdown(records) == {"lines": 4, "errors": 3, "hyphen_vs_space": 1, "boundary": 1, "letters": 1}


@pytest.mark.parametrize("correct, case", [
    ((True, True, True), "all_correct"),
    ((False, False, False), "all_wrong"),
    ((True, False, False), "only_byt5"),
    ((False, True, False), "phase1_helps"),
    ((True, True, False), "phase1_helps"),
    ((False, False, True), None),
])
def test_case_of(correct, case):
    assert case_of(dict(zip(("byt5", "lstm-phase1", "lstm-random"), correct))) == case


def test_export_uses_web_model_ids_and_has_provenance():
    data = build()
    assert [m["id"] for m in data["models"]] == ["byt5", "lstm-phase1", "lstm-random"]
    systems = {r["system"] for r in data["evaluation"]["comparison"]}
    assert {"byt5", "lstm-phase1", "lstm-random", "identity"} <= systems
    assert "phase1-gain" in {r["system"] for r in data["evaluation"]["seeds"]}
    assert len(data["provenance"]["dcs_revision"]) == 40
    assert data["phase1"]["tokens"] > 0 and data["phase1"]["rank_frequency"][0][0] == 1
