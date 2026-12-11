"""Tests for the lexicon builder and lookup, on a tiny synthetic DCS/MW."""
from src.padaccheda.lexicon import Lexicon, build, clean_mw_body, coverage

TRAIN = [
    {"target": "जाह्नवी-फेन-लेखा इव", "lemmas": [["जाह्नवी", 1], ["फेन", 2], ["लेखा", 3], ["इव", 4]]},
    {"target": "लेखा इव", "lemmas": [["लेखा", 3], ["इव", 4]]},
]
DCS = "id\tword\tgrammar\tpreverbs\tmeanings\n1\tjāhnavī\tf\t\tthe Gaṅgā\n4\tiva\tind\t\tlike; as it were\n5\tsiddhi\tf\t\tsuccess\n"
MW = (
    "<H1><h><key1>iva</key1></h><body><s>iva</s> ind. like <ls>RV.</ls>, <ls>MBh.</ls></body><tail/></H1>\n"
    "<H1><h><key1>sidDi</key1></h><body>accomplishment &amp;c.</body><tail/></H1>\n"   # SLP1: D = dh
)


def _lexicon(tmp_path):
    (tmp_path / "dict.csv").write_text(DCS, encoding="utf-8")
    (tmp_path / "mw.xml").write_text(MW, encoding="utf-8")
    build(tmp_path / "lex.sqlite", TRAIN, tmp_path / "dict.csv", tmp_path / "mw.xml")
    return Lexicon(tmp_path / "lex.sqlite")


def test_known_form_returns_counted_lemma_with_both_glosses(tmp_path):
    [cand] = _lexicon(tmp_path).lookup("इव")
    assert (cand.lemma, cand.lemma_id, cand.count) == ("इव", 4, 2)
    assert cand.meanings == ["like", "as it were"]
    assert cand.mw == ["iva ind. like"]


def test_unseen_headword_falls_back_to_itself(tmp_path):
    [cand] = _lexicon(tmp_path).lookup("सिद्धि")
    assert (cand.lemma, cand.lemma_id, cand.count) == ("सिद्धि", 5, 0)
    assert cand.mw == ["accomplishment &c."]


def test_unknown_word_has_no_candidates(tmp_path):
    assert _lexicon(tmp_path).lookup("कखग") == []


def test_coverage_counts_compound_members(tmp_path):
    stats = coverage(_lexicon(tmp_path), [{"target": "फेन-लेखा सिद्धि कखग"}])
    assert stats["words"] == 4
    assert stats["known_form"] == 0.5 and stats["any_candidate"] == 0.75


def test_clean_mw_body_removes_citation_debris():
    assert clean_mw_body("the Gaṅgā, <ls>MBh.</ls>, <ls>R.</ls>, (<ls>x</ls>) &amp;c.") == "the Gaṅgā, &c."
