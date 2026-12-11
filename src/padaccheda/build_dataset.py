"""Build the Padaccheda segmentation dataset from the DCS CoNLL-U dump.

Input : a DCS checkout (https://github.com/OliverHellwig/sanskrit), pointed at
        its dcs/data/conllu directory (files/ and lookup/chapter-info.xml).
Output: data/padaccheda/{train,val,test}.jsonl and a manifest with counts.

Each record pairs the original sandhied line with its unsandhied words:

    {"id": "dcs-351263", "work": "Hitopadeśa", "chapter_id": 2243,
     "source": "जाह्नवीफेनलेखेव यन्मूर्ध्नि",
     "target": "जाह्नवी-फेन-लेखा इव यद्-मूर्धनि",
     "lemmas": [["जाह्नवी", 88926], ["फेन", 154165], ...]}

`lemmas` is aligned one-to-one with the target split on spaces and hyphens.

Policy
------
1. Vedic texts (DCS time slot 1) are excluded by default; their sandhi and
   vocabulary differ from the classical Phase I corpus.
2. Lines with characters outside the IAST alphabet, or that do not
   round-trip through Devanagari, are dropped (see text.py).
3. Splits are by work, never by sentence, so test works are unseen. Works
   larger than --big-work-share of the data always go to train.
4. Duplicates (same letters ignoring spaces and avagraha) are removed within
   and across splits, keeping the copy in the earlier split
   (train, then val, then test).
5. Each split is shuffled with the seed, so its first N lines form a random
   sample of that split.
"""
import argparse
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from defusedxml import ElementTree as ET

from src.padaccheda.dcs import Sentence, chapter_id, read_chapter, target_text
from src.padaccheda.text import attach_avagraha, dedup_key, iast_to_devanagari

SPLITS = ("train", "val", "test")


def load_chapter_info(conllu_dir: Path) -> dict[int, tuple[str, str]]:
    """chapter id -> (work name, DCS time slot)."""
    root = ET.parse(conllu_dir / "lookup" / "chapter-info.xml").getroot()
    return {
        int(ch.findtext("chapterId")): (ch.findtext("textName"), ch.findtext("dcsTimeSlot"))
        for ch in root.iter("chapter")
    }


def to_record(sentence: Sentence, work: str, chapter: int, max_chars: int) -> tuple[dict | None, str]:
    """Convert one DCS sentence to a dataset record, or explain why not."""
    source = iast_to_devanagari(sentence.text)
    if source is None:
        return None, "source_not_iast"
    source = attach_avagraha(source)
    if len(source) > max_chars:
        return None, "too_long"

    deva = {w: iast_to_devanagari(w.unsandhied, word=True) for w in sentence.words}
    if None in deva.values():
        return None, "target_not_iast"
    target = target_text(sentence, render=deva.__getitem__)

    lemmas = [[iast_to_devanagari(w.lemma, word=True), w.lemma_id] for w in sentence.words]
    return {
        "id": f"dcs-{sentence.sent_id}",
        "work": work,
        "chapter_id": chapter,
        "source": source,
        "target": target,
        "lemmas": lemmas,
    }, "kept"


def assign_splits(work_sizes: dict[str, int], val_share: float, test_share: float,
                  big_work_share: float, seed: int) -> dict[str, str]:
    """Assign whole works to splits until val and test reach their share of
    sentences. Works are visited in a seeded random order."""
    total = sum(work_sizes.values())
    works = sorted(work_sizes)
    random.Random(seed).shuffle(works)
    filled = Counter()
    targets = {"test": test_share * total, "val": val_share * total}
    assignment = {}
    for work in works:
        split = "train"
        if work_sizes[work] <= big_work_share * total:
            split = next((s for s in ("test", "val") if filled[s] < targets[s]), "train")
        assignment[work] = split
        filled[split] += work_sizes[work]
    return assignment


def dcs_revision(conllu_dir: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(conllu_dir), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def phase1_keys(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as f:
        return {k for k in (dedup_key(line) for line in f) if k}


def split_stats(records: list[dict]) -> dict:
    words = [len(r["target"].split()) for r in records]
    members = [len(r["lemmas"]) for r in records]
    return {
        "sentences": len(records),
        "works": len({r["work"] for r in records}),
        "words": sum(words),
        "words_and_compound_members": sum(members),
        "identity_lines": sum(r["source"] == r["target"] for r in records),
        "mean_source_chars": round(sum(len(r["source"]) for r in records) / max(len(records), 1), 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Build the Padaccheda dataset from DCS")
    ap.add_argument("--dcs-conllu", required=True, help="path to <dcs repo>/dcs/data/conllu")
    ap.add_argument("--out-dir", default="data/padaccheda")
    ap.add_argument("--metrics", default="results/metrics/padaccheda_dataset.json")
    ap.add_argument("--phase1", default="data/processed/sentences.txt",
                    help="Phase I sentences, for the overlap check ('' to skip)")
    ap.add_argument("--exclude-time-slots", nargs="*", default=["1"])
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--test-share", type=float, default=0.1)
    ap.add_argument("--big-work-share", type=float, default=0.02)
    ap.add_argument("--max-chars", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    conllu_dir, out_dir, metrics_path = Path(args.dcs_conllu), Path(args.out_dir), Path(args.metrics)
    outputs = [out_dir / f"{s}.jsonl" for s in SPLITS] + [metrics_path]
    for p in outputs:
        if p.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite: {p} (use --overwrite)")
        p.parent.mkdir(parents=True, exist_ok=True)

    chapters = load_chapter_info(conllu_dir)
    excluded = set(args.exclude_time_slots)
    reasons = Counter()
    by_work = defaultdict(list)

    for path in sorted((conllu_dir / "files").rglob("*.conllu")):
        cid = chapter_id(path)
        work, slot = chapters.get(cid, (path.parent.name, None))
        for sentence in read_chapter(path):
            if slot in excluded:
                reasons["excluded_time_slot"] += 1
                continue
            if sentence is None:
                reasons["missing_unsandhied"] += 1
                continue
            record, reason = to_record(sentence, work, cid, args.max_chars)
            reasons[reason] += 1
            if record:
                by_work[work].append(record)

    assignment = assign_splits({w: len(r) for w, r in by_work.items()}, args.val_share,
                               args.test_share, args.big_work_share, args.seed)

    seen, splits, duplicates = set(), {s: [] for s in SPLITS}, Counter()
    for split in SPLITS:
        for work in sorted(w for w, s in assignment.items() if s == split):
            for record in by_work[work]:
                key = dedup_key(record["source"])
                if key in seen:
                    duplicates[split] += 1
                    continue
                seen.add(key)
                splits[split].append(record)
        random.Random(args.seed).shuffle(splits[split])

    for split, records in splits.items():
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    overlap = None
    if args.phase1 and Path(args.phase1).exists():
        keys = phase1_keys(Path(args.phase1))
        overlap = {s: sum(dedup_key(r["source"]) in keys for r in recs) for s, recs in splits.items()}

    metrics = {
        "dcs_revision": dcs_revision(conllu_dir),
        "settings": {k: v for k, v in vars(args).items() if k != "overwrite"},
        "filtering": dict(reasons),
        "duplicates_removed": dict(duplicates),
        "splits": {s: split_stats(r) for s, r in splits.items()},
        "phase1_exact_overlap": overlap,
        "works": {s: sorted(w for w, a in assignment.items() if a == s) for s in SPLITS},
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("filtering", "duplicates_removed", "splits",
                                              "phase1_exact_overlap")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
