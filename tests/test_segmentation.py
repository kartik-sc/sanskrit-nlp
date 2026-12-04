from src.segmentation.segment_sentences import build_boundary, segment_document
from src.segmentation.length_analysis import akshara_count, words_of

B = build_boundary()


def seg(t, **kw):
    return segment_document(t, B, **kw)


def test_single_danda():
    assert seg("रामः वनं गच्छति । सीता अनुगच्छति ।") == [
        "रामः वनं गच्छति ।", "सीता अनुगच्छति ।"]


def test_double_danda_run_is_one_boundary():
    assert seg("धर्मक्षेत्रे कुरुक्षेत्रे ।। समवेता युयुत्सवः ।।") == [
        "धर्मक्षेत्रे कुरुक्षेत्रे ।।", "समवेता युयुत्सवः ।।"]


def test_verse_number_stays_attached():
    got = seg("अथ योगानुशासनम् ॥ १.१ ॥ योगश्चित्तवृत्तिनिरोधः ॥ १.२ ॥")
    assert got == ["अथ योगानुशासनम् ॥ १.१ ॥", "योगश्चित्तवृत्तिनिरोधः ॥ १.२ ॥"]


def test_ascii_verse_number():
    assert seg("तत् सत् । 12 । अन्यत् ।") == ["तत् सत् । 12 ।", "अन्यत् ।"]


def test_punct_only_fragment_merged():
    assert seg("तत् सत् । । अन्यत् ।") == ["तत् सत् । ।", "अन्यत् ।"]


def test_no_terminator_tail_kept():
    assert seg("रामः गच्छति । सीता") == ["रामः गच्छति ।", "सीता"]


def test_question_mark():
    assert seg("कः त्वम्? अहं रामः ।") == ["कः त्वम्?", "अहं रामः ।"]


def test_period_not_split_by_default():
    assert seg("श्री. रामः गच्छति ।") == ["श्री. रामः गच्छति ।"]


def test_line_modes():
    t = "रामः वनं\nगच्छति ।"
    assert seg(t, line_mode="keep") == ["रामः वनं", "गच्छति ।"]
    assert seg(t, line_mode="join") == ["रामः वनं गच्छति ।"]


def test_empty_and_blank():
    assert seg("") == [] and seg("\n\n  \n") == []


def test_akshara_count():
    assert akshara_count("रामः") == 2
    assert akshara_count("धर्मक्षेत्रे") == 4   # धर् म क्षे त्रे -> ध र्म क्षे त्रे
    assert akshara_count("तस्मात्") == 3        # त स्मा त्


def test_words_of_strips_punct_and_numbers():
    assert words_of("रामः गच्छति । १२ ॥") == ["रामः", "गच्छति"]


def test_whitespace_count_includes_punctuation_tokens():
    from src.segmentation.length_analysis import whitespace_count
    assert whitespace_count("रामः गच्छति ।") == 3
    assert len(words_of("रामः गच्छति ।")) == 2


def test_closing_quote_and_bracket_stay_with_sentence():
    assert seg('सः अवदत् "गच्छामि ।" ततः सः अगच्छत् ।') == [
        'सः अवदत् "गच्छामि ।"', "ततः सः अगच्छत् ।"]
    assert seg("(रामः गच्छति ।) सीता आगच्छति ।") == ["(रामः गच्छति ।)", "सीता आगच्छति ।"]


def test_question_with_closing_quote():
    assert seg('"कः त्वम्?" इति अपृच्छत् ।') == ['"कः त्वम्?"', "इति अपृच्छत् ।"]


def test_ends_with_terminator():
    from src.segmentation.segment_sentences import ends_with_terminator as e
    assert e("रामः गच्छति ।") and e("अथ ॥ १.१ ॥") and e('"गच्छामि ।"')
    assert not e("रामः गच्छति") and not e("")


def test_default_line_mode_is_join(tmp_path):
    import json, subprocess, sys
    src = tmp_path / "n.jsonl"
    src.write_text(json.dumps({"doc_id": "1", "text": "रामः वनं\nगच्छति ।"}, ensure_ascii=False) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "src.segmentation.segment_sentences", "--input", str(src),
                    "--output-txt", str(tmp_path / "s.txt"), "--output-jsonl", str(tmp_path / "s.jsonl"),
                    "--metrics", str(tmp_path / "m.json")], check=True, capture_output=True)
    assert (tmp_path / "s.txt").read_text(encoding="utf-8").splitlines() == ["रामः वनं गच्छति ।"]


def test_akshara_om_and_avagraha():
    assert akshara_count("ॐ") == 1
    assert akshara_count("सोऽहम्") == 3   # सो ऽ(attached) ह म्  -> सो, ह, म्


def test_flags_verse_number_with_double_danda_is_not_multiple():
    from src.segmentation.error_analysis import flags
    assert "multiple_dandas_inside" not in flags("प्रकृतिनियमे प्रत्ययाऽनियमः ।। १० ।।")
    assert "multiple_dandas_inside" not in flags("अग्ने वीरवतीमिषम् ।। २ ।।")
    assert "multiple_dandas_inside" not in flags("लाघवार्थं न पुनः प्रपञ्चयतेऽत्रेति ।। ३५५।।")


def test_flags_real_multiple_and_starts_with_number():
    from src.segmentation.error_analysis import flags
    assert "multiple_dandas_inside" in flags("रामः गच्छति । सीता आगच्छति ।")
    assert "starts_with_number" in flags("१ व. शब्द निष्ठा० ।")
    assert "starts_with_number" not in flags("रामः गच्छति ।")
