import csv
from pathlib import Path
from collections import Counter

corpora = {
    "raw": "data/interim/working_1m.txt",
    "cleaned_v1": "data/processed/clean_corpus.txt",
    "cleaned_v2": "data/processed/clean_corpus_v2.txt",
}

output_dir = Path("results/tables")
output_dir.mkdir(parents=True, exist_ok=True)

for name, path in corpora.items():
    tokens = Path(path).read_text(
        encoding="utf-8"
    ).split()

    counts = Counter(tokens)

    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0])
    )

    output_path = (
        output_dir / f"frequency_full_{name}.csv"
    )

    with output_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "rank",
            "word",
            "frequency",
            "percentage"
        ])

        for rank, (word, freq) in enumerate(
            ranked, start=1
        ):
            writer.writerow([
                rank,
                word,
                freq,
                round(freq / len(tokens) * 100, 6)
            ])

    print(f"{name}: {len(counts):,} types")
    print(f"Saved: {output_path}")