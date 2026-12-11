"""Text normalisation shared by every Padaccheda stage.

Every model reads and writes NFC Devanagari, the script of the Phase I corpus.
DCS is annotated in IAST, so lines are transliterated here and checked with a
round trip: a line that does not survive IAST -> Devanagari -> IAST unchanged,
or that leaves non-Devanagari characters behind, is rejected rather than
repaired.
"""
import re
import unicodedata

from indic_transliteration import sanscript

IAST_LETTERS = "aāiīuūṛṝḷḹeoṃḥkgṅcjñṭḍṇtdnpbmyrlvśṣsh"

# A source token may contain apostrophes marking an elided initial a
# (avagraha), written either detached ('yam) or attached (yo'nubandhaḥ).
_TOKEN = rf"'?[{IAST_LETTERS}]+(?:'[{IAST_LETTERS}]+)*"
_IAST_LINE = re.compile(rf"{_TOKEN}(?: {_TOKEN})*")
_IAST_WORD = re.compile(rf"[{IAST_LETTERS}]+")

# Devanagari block, plus the word separators used in targets.
_DEVANAGARI_LINE = re.compile(r"[ऀ-ॿ -]+")

# Characters ignored when comparing lines for duplicates: separators,
# avagraha, dandas and digits.
_NOT_FOR_KEY = re.compile(r"[\sऽ।॥\-०-९0-9]")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def attach_avagraha(text: str) -> str:
    """Write an avagraha joined to the preceding word (रामो ऽपि -> रामोऽपि),
    the convention used in printed Devanagari and in the Phase I corpus."""
    return text.replace(" ऽ", "ऽ")


def iast_to_devanagari(text: str, word: bool = False) -> str | None:
    """Transliterate one IAST line (or, with word=True, a single word).

    Returns None when the input contains characters outside the IAST
    alphabet or the conversion does not round-trip exactly.
    """
    text = nfc(text)
    pattern = _IAST_WORD if word else _IAST_LINE
    if not pattern.fullmatch(text):
        return None
    deva = sanscript.transliterate(text, sanscript.IAST, sanscript.DEVANAGARI)
    if not _DEVANAGARI_LINE.fullmatch(deva):
        return None
    if sanscript.transliterate(deva, sanscript.DEVANAGARI, sanscript.IAST) != text:
        return None
    return deva


def dedup_key(text: str) -> str:
    """Letters-only form of a line, used to detect duplicates that differ only
    in spacing, avagraha, punctuation or verse numbers."""
    return _NOT_FOR_KEY.sub("", nfc(text))
