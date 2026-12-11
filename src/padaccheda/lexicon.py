"""Word -> lemma -> gloss lookup for segmented Sanskrit text.

Build (python -m src.padaccheda.lexicon ...) writes one SQLite file with:

  forms  : unsandhied form -> lemma candidates with counts, from the DCS
           training split only (test text never feeds the index)
  lemmas : DCS lemma id -> lemma, grammar and short English meanings
           (DCS dictionary.csv, CC BY 4.0)
  mw     : headword -> senses from Monier-Williams 1899 (Cologne XML,
           CC BY-NC-SA 3.0), cleaned to plain text

Lookup for a word returns lemma candidates, most frequent first. A word
never seen in training but which is itself a headword (common for compound
members such as फेन) is offered as its own lemma. Anything else is reported
as unknown. Glosses are possible dictionary meanings, not a translation of
the word in context.
"""
import argparse
import csv
import html
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from indic_transliteration import sanscript

from src.padaccheda.metrics import LEVELS
from src.padaccheda.text import iast_to_devanagari

MAX_MW_SENSES = 8
MAX_SENSE_CHARS = 300

SCHEMA = """
CREATE TABLE forms  (form TEXT, lemma TEXT, lemma_id INTEGER, count INTEGER);
CREATE TABLE lemmas (lemma_id INTEGER PRIMARY KEY, lemma TEXT, grammar TEXT, meanings TEXT);
CREATE TABLE mw     (headword TEXT, sense INTEGER, text TEXT);
CREATE INDEX forms_form ON forms(form);
CREATE INDEX lemmas_lemma ON lemmas(lemma);
CREATE INDEX mw_headword ON mw(headword);
"""


@dataclass
class Candidate:
    lemma: str
    lemma_id: int | None
    count: int
    grammar: str = ""
    meanings: list[str] = field(default_factory=list)   # DCS
    mw: list[str] = field(default_factory=list)          # Monier-Williams


class Lexicon:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

    def lookup(self, word: str) -> list[Candidate]:
        rows = self.db.execute(
            "SELECT lemma, lemma_id, count FROM forms WHERE form = ? ORDER BY count DESC", (word,)
        ).fetchall()
        if not rows and self._is_headword(word):
            rows = [(word, self._lemma_id(word), 0)]
        return [self._describe(Candidate(lemma, lemma_id, count)) for lemma, lemma_id, count in rows]

    def _is_headword(self, word: str) -> bool:
        return bool(self._lemma_id(word) or self._mw(word))

    def _lemma_id(self, lemma: str) -> int | None:
        row = self.db.execute("SELECT lemma_id FROM lemmas WHERE lemma = ? LIMIT 1", (lemma,)).fetchone()
        return row[0] if row else None

    def _mw(self, headword: str) -> list[str]:
        rows = self.db.execute("SELECT text FROM mw WHERE headword = ? ORDER BY sense", (headword,))
        return [text for (text,) in rows]

    def _describe(self, cand: Candidate) -> Candidate:
        if cand.lemma_id is not None:
            row = self.db.execute("SELECT grammar, meanings FROM lemmas WHERE lemma_id = ?",
                                  (cand.lemma_id,)).fetchone()
            if row:
                cand.grammar = row[0]
                cand.meanings = [m.strip() for m in row[1].split(";") if m.strip()]
        cand.mw = self._mw(cand.lemma)
        return cand


# ---------------------------------------------------------------- building

_MW_ENTRY = re.compile(r"<H\d[A-Z]?><h><key1>([^<]+)</key1>.*?<body>(.*?)</body>")
_MW_DROP = re.compile(r"<(ls|info|hom|pc|L)\b[^>]*?(/>|>.*?</\1>)")
_MW_SANSKRIT = re.compile(r"<s>(.*?)</s>")
_TAG = re.compile(r"<[^>]+>")


def slp1_to(text: str, scheme: str) -> str:
    """SLP1 -> IAST or Devanagari, dropping MW's accent marks (/ \\ ^)."""
    return sanscript.transliterate(re.sub(r"[/\\^]", "", text), sanscript.SLP1, scheme)


def clean_mw_body(body: str) -> str:
    """Plain-text sense: citations dropped, Sanskrit in IAST, and the commas
    left behind by removed citations collapsed."""
    body = _MW_DROP.sub("", body)
    body = _MW_SANSKRIT.sub(lambda m: slp1_to(m.group(1), sanscript.IAST), body)
    text = " ".join(html.unescape(_TAG.sub("", body)).split())
    text = re.sub(r"\s+([,;.)\]])", r"\1", text)
    text = re.sub(r"\(\s*[,;]*\s*\)|\[\s*[,;]*\s*\]", "", text)      # emptied brackets
    text = re.sub(r"([,;])(?:\s*[,;])+", r"\1", text)                 # ",,," -> ","
    text = re.sub(r"([,;])\s*([.)\]])", r"\2", text)
    text = " ".join(text.split()).strip(" ,;")
    return text if len(text) <= MAX_SENSE_CHARS else text[:MAX_SENSE_CHARS].rsplit(" ", 1)[0] + " …"


def read_mw(path: Path):
    """Yield (Devanagari headword, sense text) in dictionary order."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            m = _MW_ENTRY.match(line)
            if m and (text := clean_mw_body(m.group(2))):
                yield slp1_to(m.group(1), sanscript.DEVANAGARI), text


def read_dcs_dictionary(path: Path):
    """Yield (lemma id, Devanagari lemma, grammar, meanings)."""
    with Path(path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            lemma = iast_to_devanagari(row["word"] or "", word=True)
            if lemma and row["id"].isdigit():
                yield int(row["id"]), lemma, row["grammar"] or "", row["meanings"] or ""


def count_forms(train: list[dict]) -> Counter:
    counts = Counter()
    for r in train:
        for form, (lemma, lemma_id) in zip(LEVELS["members"].split(r["target"]), r["lemmas"]):
            if lemma:
                counts[form, lemma, lemma_id] += 1
    return counts


def build(db_path: Path, train: list[dict], dcs_dictionary: Path, mw_xml: Path) -> dict:
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    forms = count_forms(train)
    db.executemany("INSERT INTO forms VALUES (?, ?, ?, ?)", ((f, l, i, n) for (f, l, i), n in forms.items()))
    db.executemany("INSERT OR IGNORE INTO lemmas VALUES (?, ?, ?, ?)", read_dcs_dictionary(dcs_dictionary))

    senses, rows = Counter(), []
    for headword, text in read_mw(mw_xml):
        if senses[headword] < MAX_MW_SENSES:
            senses[headword] += 1
            rows.append((headword, senses[headword], text))
    db.executemany("INSERT INTO mw VALUES (?, ?, ?)", rows)
    db.commit()
    stats = {"form_lemma_pairs": len(forms), "forms": len({f for f, _, _ in forms}),
             "dcs_lemmas": db.execute("SELECT COUNT(*) FROM lemmas").fetchone()[0],
             "mw_headwords": len(senses), "mw_senses": len(rows)}
    db.close()
    return stats


def coverage(lexicon: Lexicon, records: list[dict]) -> dict:
    """Share of gold words (incl. compound members) the lexicon can explain."""
    tally = Counter()
    for r in records:
        for word in LEVELS["members"].split(r["target"]):
            cands = lexicon.lookup(word)
            tally["words"] += 1
            tally["known_form"] += any(c.count for c in cands)
            tally["any_candidate"] += bool(cands)
            tally["with_gloss"] += any(c.meanings or c.mw for c in cands)
            tally["with_mw_gloss"] += any(c.mw for c in cands)
    n = tally.pop("words")
    return {"words": n, **{k: round(v / n, 4) for k, v in tally.items()}}


def main():
    # utils pulls in torch; keep it out of the import path the API uses.
    from src.padaccheda.utils import read_jsonl, write_json

    ap = argparse.ArgumentParser(description="Build the Padaccheda lexicon (SQLite)")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--dcs-dictionary", required=True, help="<dcs repo>/dcs/data/conllu/lookup/dictionary.csv")
    ap.add_argument("--mw-xml", required=True, help="Cologne mw.xml (mwxml.zip)")
    ap.add_argument("--out", default="data/padaccheda/lexicon.sqlite")
    ap.add_argument("--coverage-size", type=int, default=5_000)
    ap.add_argument("--metrics", default="results/metrics/padaccheda_lexicon.json")
    args = ap.parse_args()

    data_dir, out = Path(args.data_dir), Path(args.out)
    stats = build(out, read_jsonl(data_dir / "train.jsonl"), Path(args.dcs_dictionary), Path(args.mw_xml))
    stats["test_coverage"] = coverage(Lexicon(out), read_jsonl(data_dir / "test.jsonl", args.coverage_size))
    write_json(Path(args.metrics), stats)
    print(stats)


if __name__ == "__main__":
    main()
