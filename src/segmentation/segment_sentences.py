"""Sentence segmentation for Sanskrit (Devanagari) text.

Input : data/processed/normalized_corpus.jsonl  (fields: doc_id, text, type)
Output: one sentence per line (txt), the same sentences with doc ids (jsonl),
        and a metrics JSON.

Rules
-----
1. A single danda (।) or double danda (॥) ends a sentence / half-verse / verse.
   Runs such as "।।" or "॥॥" count as ONE boundary.
2. A verse number after a danda, e.g. "॥ १.२.३ ॥" or "। 12 ।", stays attached
   to the sentence it closes instead of becoming a sentence of its own.
3. "?" and "!" end a sentence only when followed by whitespace or end of line.
4. "." ends a sentence only with --split-on-period (it is often an
   abbreviation or OCR noise in this corpus).
5. A fragment with no letters at all (only punctuation/digits) is merged into
   the previous sentence rather than emitted alone.
6. Terminators are KEPT at the end of each sentence (nothing is destroyed).
7. Closing quotes/brackets directly after a terminator ( ।" ।) ॥' ) stay with
   the sentence they close.
8. Newlines: --line-mode join (default) glues the lines of one paragraph
   together and only splits at terminators or blank lines; --line-mode keep
   treats every newline as a boundary.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import regex

NUM = r"\p{Nd}+(?:[.\-–]\p{Nd}+)*"
CLOSERS = "\\)\\]\\}\"'”’»"            # characters that may close a quote/bracket
_AFTER = rf"(?=[\s{CLOSERS}]|$)"


def build_boundary(split_on_period=False):
    enders = rf"[।॥]+|[?!]+{_AFTER}"
    if split_on_period:
        enders += rf"|\.+{_AFTER}"
    return regex.compile(
        rf"(?:{enders})(?:\s*{NUM}\s*[।॥]+)?[{CLOSERS}]*"
    )


_TRAIL = regex.compile(rf"[\s{CLOSERS}]+$")


def ends_with_terminator(sentence, split_on_period=False):
    """True if the sentence ends in a danda / double danda / ? / ! (a verse
    number and closing quotes/brackets are looked through)."""
    t = _TRAIL.sub("", sentence)
    return bool(t) and t[-1] in ("।॥?!" + ("." if split_on_period else ""))


LETTER = regex.compile(r"\p{L}")


def split_paragraph(text, boundary):
    """Split one paragraph (no newlines) into sentences."""
    sentences, start = [], 0
    for m in boundary.finditer(text):
        piece = text[start:m.end()].strip()
        start = m.end()
        if not piece:
            continue
        if not LETTER.search(piece) and sentences:
            sentences[-1] += " " + piece  # rule 5
        else:
            sentences.append(piece)
    tail = text[start:].strip()
    if tail:
        if not LETTER.search(tail) and sentences:
            sentences[-1] += " " + tail
        else:
            sentences.append(tail)
    return sentences


def segment_document(text, boundary, line_mode="keep"):
    lines = text.split("\n")
    if line_mode == "join":
        paragraphs, buf = [], []
        for line in lines:
            if line.strip():
                buf.append(line.strip())
            elif buf:
                paragraphs.append(" ".join(buf))
                buf = []
        if buf:
            paragraphs.append(" ".join(buf))
    else:
        paragraphs = [l.strip() for l in lines if l.strip()]
    out = []
    for p in paragraphs:
        out.extend(split_paragraph(p, boundary))
    return out


def main():
    ap = argparse.ArgumentParser(description="Sanskrit sentence segmentation")
    ap.add_argument("--input", default="data/processed/normalized_corpus.jsonl")
    ap.add_argument("--output-txt", default="data/processed/sentences.txt")
    ap.add_argument("--output-jsonl", default="data/processed/sentences.jsonl")
    ap.add_argument("--metrics", default="results/metrics/segmentation.json")
    ap.add_argument("--line-mode", choices=["keep", "join"], default="join")
    ap.add_argument("--split-on-period", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    outs = [Path(args.output_txt), Path(args.output_jsonl), Path(args.metrics)]
    for p in outs:
        if p.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite: {p} (use --overwrite)")
        p.parent.mkdir(parents=True, exist_ok=True)

    boundary = build_boundary(args.split_on_period)
    stats = Counter()
    with open(args.input, encoding="utf-8") as src, \
         outs[0].open("w", encoding="utf-8", newline="\n") as ftxt, \
         outs[1].open("w", encoding="utf-8", newline="\n") as fjs:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            sents = segment_document(row["text"], boundary, args.line_mode)
            stats["documents"] += 1
            for i, s in enumerate(sents):
                ftxt.write(s + "\n")
                fjs.write(json.dumps({"doc_id": row.get("doc_id"), "idx": i,
                                      "text": s}, ensure_ascii=False) + "\n")
                stats["sentences"] += 1
                t = _TRAIL.sub("", s)
                if t.endswith("॥"):
                    stats["ending_double_danda"] += 1
                elif t.endswith("।"):
                    stats["ending_single_danda"] += 1
                elif ends_with_terminator(s, args.split_on_period):
                    stats["ending_other_terminator"] += 1
                else:
                    stats["no_terminator_ending"] += 1

    metrics = {"input": args.input, "line_mode": args.line_mode,
               "split_on_period": args.split_on_period, **stats}
    Path(args.metrics).write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
