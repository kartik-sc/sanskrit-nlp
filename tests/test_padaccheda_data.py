"""Tests for the Padaccheda dataset builder (DCS reader, text policy, splits)."""
import re

from src.padaccheda.build_dataset import assign_splits, to_record
from src.padaccheda.dcs import chapter_id, read_chapter, target_text
from src.padaccheda.text import attach_avagraha, dedup_key, iast_to_devanagari

# Two sentences from DCS, Hitopadeśa chapter 0 (trimmed MISC fields).
CHAPTER = """\
## text: Hitopadeśa
## chapter_id: 2243
# text = jāhnavīphenalekheva yanmūrdhni
# sent_id = 351263
1-4\tjāhnavīphenalekheva\t_\t_\t_\t_\t_\t_\t_\t_
1\tjāhnavī\tjāhnavī\tNOUN\t_\tCase=Cpd\t_\t_\t_\tLemmaId=88926|Unsandhied=jāhnavī
2\tphena\tphena\tNOUN\t_\tCase=Cpd\t_\t_\t_\tLemmaId=154165|Unsandhied=phena
3\tlekhā\tlekhā\tNOUN\t_\tCase=Nom|Gender=Fem|Number=Sing\t_\t_\t_\tLemmaId=81504|Unsandhied=lekhā
4\tiva\tiva\tPART\t_\t\t_\t_\t_\tLemmaId=63807|Unsandhied=iva
5-6\tyanmūrdhni\t_\t_\t_\t_\t_\t_\t_\t_
5\tyad\tyad\tPRON\t_\tCase=Cpd\t_\t_\t_\tLemmaId=37877|Unsandhied=yad
6\tmūrdhani\tmūrdhan\tNOUN\t_\tCase=Loc\t_\t_\t_\tLemmaId=136454|Unsandhied=mūrdhani

# text = śruto hitopadeśo 'yaṃ
# sent_id = 351264
1\tśruto\tśru\tVERB\t_\tCase=Nom\t_\t_\t_\tLemmaId=157409|Unsandhied=śrutaḥ
2\thitopadeśo\thitopadeśa\tNOUN\t_\tCase=Nom\t_\t_\t_\tLemmaId=110030|Unsandhied=hitopadeśaḥ
3\t'yaṃ\tidam\tPRON\t_\tCase=Nom\t_\t_\t_\tLemmaId=37876|Unsandhied=ayam
"""


def _sentences(tmp_path, text=CHAPTER):
    path = tmp_path / "Hitopadeśa-0000-Hitop, 0-2243.conllu"
    path.write_text(text, encoding="utf-8")
    return list(read_chapter(path))


def test_chapter_id_from_filename(tmp_path):
    assert chapter_id(tmp_path / "Hitopadeśa-0000-Hitop, 0-2243.conllu") == 2243


def test_compound_members_are_hyphenated_and_sandhi_is_split(tmp_path):
    first, second = _sentences(tmp_path)
    assert target_text(first) == "jāhnavī-phena-lekhā iva yad-mūrdhani"
    assert target_text(second) == "śrutaḥ hitopadeśaḥ ayam"


def test_record_is_devanagari_with_attached_avagraha_and_aligned_lemmas(tmp_path):
    first, second = _sentences(tmp_path)
    record, reason = to_record(second, "Hitopadeśa", 2243, max_chars=256)
    assert reason == "kept"
    assert record["source"] == "श्रुतो हितोपदेशोऽयं"
    assert record["target"] == "श्रुतः हितोपदेशः अयम्"

    record, _ = to_record(first, "Hitopadeśa", 2243, max_chars=256)
    assert record["target"] == "जाह्नवी-फेन-लेखा इव यद्-मूर्धनि"
    members = re.split(r"[ -]", record["target"])
    assert len(members) == len(record["lemmas"])
    assert record["lemmas"][-1] == ["मूर्धन्", 136454]


def test_sentence_without_unsandhied_form_is_rejected(tmp_path):
    broken = CHAPTER.replace("|Unsandhied=iva", "")
    first, second = _sentences(tmp_path, broken)
    assert first is None and second is not None


def test_long_lines_are_dropped(tmp_path):
    first, _ = _sentences(tmp_path)
    assert to_record(first, "Hitopadeśa", 2243, max_chars=10) == (None, "too_long")


def test_non_iast_input_is_rejected():
    assert iast_to_devanagari("praüga") is None      # diaeresis is not IAST here
    assert iast_to_devanagari("rāma_") is None
    assert iast_to_devanagari("kṛṣṇaḥ") == "कृष्णः"
    assert iast_to_devanagari("ayam", word=True) == "अयम्"
    assert iast_to_devanagari("a b", word=True) is None
    assert iast_to_devanagari("yo'nubandhaḥ") == "योऽनुबन्धः"   # attached avagraha
    assert iast_to_devanagari("yo'nubandhaḥ", word=True) is None  # targets have none


def test_avagraha_and_dedup_key():
    assert attach_avagraha("रामो ऽपि") == "रामोऽपि"
    assert dedup_key("रामोऽपि वनं ॥ १२ ॥") == "रामोपिवनं"
    assert dedup_key("रामो ऽपि") == dedup_key("रामोऽपि")


def test_assign_splits_is_deterministic_and_keeps_big_works_in_train():
    sizes = {"big": 500, **{f"w{i}": 10 for i in range(50)}}
    first = assign_splits(sizes, 0.1, 0.1, big_work_share=0.2, seed=13)
    assert first == assign_splits(sizes, 0.1, 0.1, big_work_share=0.2, seed=13)
    assert first["big"] == "train"
    held_out = {s: sum(sizes[w] for w, a in first.items() if a == s) for s in ("val", "test")}
    assert all(100 <= n < 110 for n in held_out.values())  # 10% of 1000, one work of slack
