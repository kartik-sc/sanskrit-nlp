"""Tests for the alignment and the HTTP API, with stub splitters (no weights)."""
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.padaccheda.api import RateLimiter, create_app
from src.padaccheda.lexicon import Lexicon, build
from src.padaccheda.sandhi import align, graphemes

SPLITS = {
    "कर्मण्येवाधिकारस्ते": "कर्मणि एव अधिकारः ते",
    "धर्मक्षेत्रे": "धर्म-क्षेत्रे",
}


def stub(sources: list[str]) -> list[str]:
    return [SPLITS.get(s, s) for s in sources]


@pytest.fixture
def client(tmp_path):
    (tmp_path / "dict.csv").write_text("id\tword\tgrammar\tpreverbs\tmeanings\n4\tiva\tind\t\tlike; as it were\n",
                                       encoding="utf-8")
    (tmp_path / "mw.xml").write_text("<H1><h><key1>iva</key1></h><body>like</body><tail/></H1>\n", encoding="utf-8")
    build(tmp_path / "lex.sqlite", [{"target": "इव", "lemmas": [["इव", 4]]}], tmp_path / "dict.csv", tmp_path / "mw.xml")
    lexicon = Lexicon(tmp_path / "lex.sqlite")
    app = create_app(lambda: ({"byt5": stub, "lstm-phase1": lambda s: list(s)}, lexicon))
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------------ alignment

def test_graphemes_keep_conjuncts_and_vowel_signs_whole():
    assert "".join(graphemes("ण्येवा")) == "ण्येवा"
    assert all(not g.startswith(("्", "े", "ा")) for g in graphemes("कर्मण्येवाधिकारस्ते"))


def test_alignment_rebuilds_both_sides():
    spans = align("कर्मण्येवाधिकारस्ते", "कर्मणि एव अधिकारः ते")
    assert "".join(s.source for s in spans) == "कर्मण्येवाधिकारस्ते"
    assert "".join(s.target for s in spans) == "कर्मणि एव अधिकारः ते"
    assert {s.kind for s in spans} == {"same", "rewrite"}


def test_inserted_hyphen_is_a_boundary_not_a_rewrite():
    kinds = [(s.source, s.target, s.kind) for s in align("धर्मक्षेत्रे", "धर्म-क्षेत्रे")]
    assert ("", "-", "boundary") in kinds
    assert "rewrite" not in {k for *_, k in kinds}


def test_unchanged_and_empty_lines():
    assert [s.kind for s in align("मा", "मा")] == ["same"]
    assert align("", "") == []


# ------------------------------------------------------------------ API

def test_health_lists_loaded_models_best_first(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "models": ["byt5", "lstm-phase1"], "default_model": "byt5", "lexicon": True}


def test_split_keeps_punctuation_and_returns_words_with_iast(client):
    body = client.post("/split", json={"text": "कर्मण्येवाधिकारस्ते ।"}).json()
    assert body["model"] == "byt5"
    assert body["output"] == "कर्मणि एव अधिकारः ते ।"
    assert [w["text"] for w in body["words"]] == ["कर्मणि", "एव", "अधिकारः", "ते"]
    assert body["words"][0]["iast"] == "karmaṇi"
    assert "".join(s["target"] for s in body["alignment"]) == body["output"]


def test_split_accepts_iast_input(client):
    body = client.post("/split", json={"text": "dharmakṣetre"}).json()
    assert body["input"] == "धर्मक्षेत्रे"
    assert body["words"] == [{"text": "धर्म-क्षेत्रे", "iast": "dharma-kṣetre"}]


def test_compare_runs_every_loaded_model(client):
    body = client.post("/compare", json={"text": "धर्मक्षेत्रे"}).json()
    assert [r["model"] for r in body["results"]] == ["byt5", "lstm-phase1"]
    assert [r["output"] for r in body["results"]] == ["धर्म-क्षेत्रे", "धर्मक्षेत्रे"]


@pytest.mark.parametrize("payload, status", [
    ({"text": ""}, 422),
    ({"text": "क" * 2001}, 422),
    ({"text": "क", "model": "gpt"}, 422),
    ({"text": "क", "model": "lstm-random"}, 503),
])
def test_split_rejects_bad_requests(client, payload, status):
    assert client.post("/split", json=payload).status_code == status


def test_split_defaults_to_the_best_loaded_model():
    with TestClient(create_app(lambda: ({"lstm-random": stub}, None))) as c:
        assert c.post("/split", json={"text": "धर्मक्षेत्रे"}).json()["model"] == "lstm-random"
    with TestClient(create_app(lambda: ({}, None))) as c:
        response = c.post("/split", json={"text": "धर्मक्षेत्रे"})
        assert (response.status_code, response.json()["detail"]) == (503, "no model is loaded")


def test_lookup_labels_corpus_frequency(client):
    body = client.get("/lookup/इव").json()
    [cand] = body["candidates"]
    assert (cand["lemma"], cand["lemma_iast"], cand["dcs_frequency"]) == ("इव", "iva", 1)
    assert cand["dcs_glosses"] == ["like", "as it were"]
    assert cand["mw_definitions"] == ["like"]


def test_lookup_unknown_word_is_empty_not_an_error(client):
    assert client.get("/lookup/कखग").json()["candidates"] == []


def test_a_failing_model_returns_a_clear_500():
    def broken(sources: list[str]) -> list[str]:
        raise MemoryError

    with TestClient(create_app(lambda: ({"byt5": broken}, None))) as c:
        response = c.post("/split", json={"text": "धर्मक्षेत्रे"})
    assert response.status_code == 500
    assert response.json()["detail"] == "byt5 failed on this text (MemoryError)"


def test_a_request_that_cannot_get_the_model_in_time_is_refused(monkeypatch):
    import threading

    from src.padaccheda import api

    monkeypatch.setattr(api, "QUEUE_SECONDS", 0.1)
    entered, release = threading.Event(), threading.Event()

    def slow(sources: list[str]) -> list[str]:
        entered.set()
        release.wait(5)
        return sources

    with TestClient(create_app(lambda: ({"byt5": slow}, None))) as c:
        first = threading.Thread(target=c.post, args=("/split",), kwargs={"json": {"text": "मा"}})
        first.start()
        entered.wait(5)
        busy = c.post("/split", json={"text": "मा"})
        release.set()
        first.join()
        assert busy.status_code == 503
        assert c.post("/split", json={"text": "मा"}).status_code == 200


def test_rate_limit_refuses_a_busy_client_with_retry_after(monkeypatch):
    from src.padaccheda import api

    monkeypatch.setattr(api, "RATE_LIMIT", 2)
    with TestClient(create_app(lambda: ({"byt5": stub}, None))) as c:
        codes = [c.post("/split", json={"text": "मा"}).status_code for _ in range(2)]
        refused = c.post("/compare", json={"text": "मा"})
        other = c.post("/split", json={"text": "मा"}, headers={"x-forwarded-for": "203.0.113.7"})
        health = c.get("/health")
    assert codes == [200, 200]
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) > 0
    assert refused.json()["detail"].startswith("too many requests")
    assert other.status_code == 200
    assert health.status_code == 200


def test_rate_limit_window_slides():
    request = SimpleNamespace(headers={}, client=SimpleNamespace(host="198.51.100.1"))
    limiter = RateLimiter(1, window=0.05)
    limiter(request)
    with pytest.raises(HTTPException):
        limiter(request)
    time.sleep(0.06)
    limiter(request)
