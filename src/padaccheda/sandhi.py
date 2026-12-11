"""Alignment between a line and its segmented form, for display.

The alignment is a diff over grapheme clusters (aksharas such as क्ष or ण्ये
stay whole), so a highlighted change never cuts a vowel sign or virama off
its consonant. It shows *what* the model rewrote and where it put word
boundaries; it does not know which sandhi rule, if any, explains a change.
"""
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

import regex

SpanKind = Literal["same", "boundary", "rewrite"]
BOUNDARY_MARKS = " -"


@dataclass(frozen=True)
class Span:
    source: str
    target: str
    kind: SpanKind   # boundary: only a space or hyphen was inserted


def graphemes(text: str) -> list[str]:
    """Split text into Unicode grapheme clusters so signs stay attached to aksharas."""
    return regex.findall(r"\X", text)


def _kind(source: str, target: str) -> SpanKind:
    if source == target:
        return "same"
    if not source and not target.strip(BOUNDARY_MARKS):
        return "boundary"
    return "rewrite"


def align(source: str, output: str) -> list[Span]:
    """Spans covering `source` and `output` left to right: joining the
    sources gives `source`, joining the targets gives `output`."""
    a, b = graphemes(source), graphemes(output)
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    spans = []
    for _, i1, i2, j1, j2 in matcher.get_opcodes():
        src, tgt = "".join(a[i1:i2]), "".join(b[j1:j2])
        spans.append(Span(src, tgt, _kind(src, tgt)))
    return spans
