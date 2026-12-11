"""Reader for the Digital Corpus of Sanskrit (DCS) CoNLL-U dump.

Each chapter file holds sentences like:

    # text = jāhnavīphenalekheva yanmūrdhni
    1-4  jāhnavīphenalekheva  _ ...
    1    jāhnavī  jāhnavī  NOUN  _  Case=Cpd  ...  LemmaId=88926|...|Unsandhied=jāhnavī
    ...

`# text` is the original sandhied line. A range row (`1-4`) groups the words
that are written together as one space-separated token; every word row gives
the unsandhied form, lemma and morphology.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator


@dataclass(frozen=True)
class Word:
    unsandhied: str
    lemma: str
    lemma_id: int | None
    is_compound_member: bool


@dataclass(frozen=True)
class Sentence:
    sent_id: str
    text: str
    tokens: tuple[tuple[Word, ...], ...]  # words grouped by surface token

    @property
    def words(self) -> list[Word]:
        return [w for token in self.tokens for w in token]


def chapter_id(path: Path) -> int:
    """`Hitopadeśa-0000-Hitop, 0-2243.conllu` -> 2243."""
    return int(path.stem.rsplit("-", 1)[1])


def _misc(field: str) -> dict[str, str]:
    pairs = (item.split("=", 1) for item in field.split("|") if "=" in item)
    return dict(pairs)


def _word(cols: list[str]) -> Word | None:
    misc = _misc(cols[9])
    if "Unsandhied" not in misc:
        return None
    lemma_id = misc.get("LemmaId")
    return Word(
        unsandhied=misc["Unsandhied"],
        lemma=cols[2],
        lemma_id=int(lemma_id) if lemma_id and lemma_id.isdigit() else None,
        is_compound_member="Case=Cpd" in cols[5].split("|"),
    )


def _group_tokens(rows: list[list[str]]) -> tuple[tuple[Word, ...], ...] | None:
    """Group word rows into surface tokens using the range rows.

    Returns None if any word lacks an unsandhied form: targets are never
    reconstructed from guesses.
    """
    tokens, i = [], 0
    while i < len(rows):
        first = rows[i][0]
        if "-" in first:
            lo, hi = map(int, first.split("-"))
            members = rows[i + 1:i + 2 + hi - lo]
            i += 2 + hi - lo
        else:
            members = [rows[i]]
            i += 1
        words = [_word(cols) for cols in members]
        if not words or None in words:
            return None
        tokens.append(tuple(words))
    return tuple(tokens)


def read_chapter(path: Path) -> Iterator[Sentence | None]:
    """Yield the sentences of one chapter; unusable sentences yield None so
    the caller can count them."""
    text, sent_id, rows = None, "", []

    def finish():
        if text is None:
            return None
        tokens = _group_tokens(rows)
        return Sentence(sent_id, text, tokens) if tokens else None

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# text = "):
            if text is not None:
                yield finish()
            text, sent_id, rows = line[len("# text = "):], "", []
        elif line.startswith("# sent_id = "):
            sent_id = line[len("# sent_id = "):]
        elif line and line[0].isdigit():
            cols = line.split("\t")
            if "." not in cols[0]:  # skip empty nodes
                rows.append(cols)
    if text is not None:
        yield finish()


def target_text(sentence: Sentence, render: Callable[[Word], str] = lambda w: w.unsandhied) -> str:
    """Unsandhied words separated by spaces, with the members of a compound
    joined by hyphens (the Hellwig & Nehrdich 2018 convention).

    A hyphen is only placed inside one surface token, so a compound member
    followed by a space in the source keeps that space. `render` turns a word
    into text, e.g. to transliterate it.
    """
    parts = []
    for token in sentence.tokens:
        out = render(token[0])
        for prev, word in zip(token, token[1:]):
            out += ("-" if prev.is_compound_member else " ") + render(word)
        parts.append(out)
    return " ".join(parts)
