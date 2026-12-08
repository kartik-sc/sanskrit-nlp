
import argparse  # Read the cleaning command's options.
import json  # Load normalized JSONL records and write metrics.
import hashlib  # Calculate a digest for the cleaned corpus.
import unicodedata  # Check Unicode mark categories.
from pathlib import Path  # Resolve source and output paths.
from collections import Counter  # Count normalized and cleaned tokens.

import regex  # Match Devanagari, Latin, numbers, and punctuation.


parser = argparse.ArgumentParser(  # Configure the lexical cleaner CLI.
    description="Refined Sanskrit lexical cleaning"  # Describe the cleaning task.
)  # Finish creating the argument parser.

parser.add_argument(  # Add the normalized corpus input option.
    "--input",  # Name the input-path flag.
    default="data/processed/normalized_corpus.jsonl",  # Set the default source file.
)  # Finish registering the input option.

parser.add_argument(  # Add the cleaned corpus output option.
    "--output",  # Name the output-path flag.
    default="data/processed/clean_corpus_v2.txt",  # Set the default clean corpus.
)  # Finish registering the output option.

parser.add_argument(  # Add the cleaning metrics output option.
    "--metrics",  # Name the metrics-path flag.
    default="results/metrics/working_1m_cleaning_v2.json",  # Set the default report.
)  # Finish registering the metrics option.

args = parser.parse_args()  # Read the supplied command-line arguments.

input_path = Path(args.input)  # Resolve the normalized corpus path.
output_path = Path(args.output)  # Resolve the cleaned text path.
metrics_path = Path(args.metrics)  # Resolve the cleaning metrics path.

for path in [output_path, metrics_path]:  # Protect both generated output files.
    if path.exists():  # Check whether this output already exists.
        raise FileExistsError(f"Refusing to overwrite: {path}")  # Prevent accidental overwrite.

    path.parent.mkdir(parents=True, exist_ok=True)  # Create the output folder if needed.


# Devanagari letters
devanagari_letter = regex.compile(  # Match Devanagari letters for valid words.
    r"[\p{Script=Devanagari}&&\p{L}]",  # Require both script and letter properties.
    flags=regex.V1,  # Enable set intersection in the Unicode pattern.
)  # Finish compiling the Devanagari letter pattern.

# Devanagari letters and marks
devanagari_character = regex.compile(  # Match Devanagari letters and marks.
    r"[\p{Script=Devanagari}&&[\p{L}\p{M}]]",  # Allow letters and combining marks.
    flags=regex.V1,  # Enable Unicode property set intersections.
)  # Finish compiling the Devanagari character pattern.

latin = regex.compile(r"\p{Script=Latin}")  # Match Latin-script characters.
number = regex.compile(r"\p{N}")  # Match any Unicode number.

punctuation_only = regex.compile(r"^\p{P}+$")  # Match tokens made only of punctuation.
punctuation_edges = regex.compile(r"^\p{P}+|\p{P}+$")  # Match punctuation at token edges.

# Selected internal punctuation separators
internal_separator = regex.compile(  # Find punctuation that may split valid words.
    r'[-‐‑‒–—।॥,;:!?."“”]+'  # Include dashes, danda, commas, and quotes.
)  # Finish compiling the internal separator pattern.

# Additional Vedic accent marks
vedic_marks = {"\u0951", "\u0952"}  # Preserve the two common Vedic accents.

join_controls = {"\u200c", "\u200d"}  # Preserve zero-width join controls.

stats = Counter()  # Track cleaning actions and document totals.

normalized_counts = Counter()  # Count tokens before lexical cleaning.
cleaned_counts = Counter()  # Count tokens retained after lexical cleaning.

examples = {}  # Keep representative examples for each cleaning action.


def record(category, example):  # Count an action and save a sample.
    stats[category] += 1  # Increment this action's occurrence count.

    items = examples.setdefault(category, [])  # Get or create its sample list.

    if len(items) < 20 and example not in items:  # Keep at most twenty unique samples.
        items.append(example)  # Save this distinct example.


def valid_word(word):  # Check whether a candidate uses allowed script characters.
    if not devanagari_letter.search(word):  # Require at least one Devanagari letter.
        return False  # Reject words without a Devanagari letter.

    for char in word:  # Inspect each character in the candidate word.
        if devanagari_character.fullmatch(char):  # Allow Devanagari letters and marks.
            continue  # Check the next character.

        if char in vedic_marks:  # Allow the selected Vedic accent marks.
            continue  # Check the next character.

        if char in join_controls:  # Allow ZWNJ and ZWJ controls.
            continue  # Check the next character.

        # Combining marks in Vedic Extensions
        if (  # Check for combining marks in the Vedic Extensions block.
            "\u1cd0" <= char <= "\u1cff"  # Require a code point in that block.
            and unicodedata.category(char).startswith("M")  # Require a mark category.
        ):  # Allow only qualifying Vedic combining marks.
            continue  # Check the next character.

        return False  # Reject any character outside the allowed set.

    return True  # Accept when every character is allowed.


def clean_token(token):  # Clean one token or split it into valid words.
    if punctuation_only.fullmatch(token):  # Detect standalone punctuation tokens.
        record("removed_punctuation_only", token)  # Record the removed punctuation.
        return []  # Emit no words for punctuation-only input.

    candidate = punctuation_edges.sub("", token)  # Strip punctuation from both edges.

    if not candidate:  # Check whether stripping removed the whole token.
        record("removed_empty", token)  # Record the token that became empty.
        return []  # Emit no words for an empty candidate.

    # Avoid speculative OCR correction.
    if latin.search(candidate):  # Reject Latin text rather than guessing corrections.
        record("removed_latin_tokens", token)  # Record the rejected Latin token.
        return []  # Emit no Latin-containing candidates.

    if number.search(candidate):  # Reject tokens containing any Unicode number.
        record("removed_numeric_tokens", token)  # Record the rejected numeric token.
        return []  # Emit no number-containing candidates.

    # Preserve already valid word forms.
    if valid_word(candidate):  # Keep candidates already valid as one word.
        if candidate != token:  # Check whether edge punctuation was removed.
            stats["stripped_edge_punctuation"] += 1  # Count stripped punctuation.

        if any(  # Look for preserved Vedic accents or extension marks.
            char in vedic_marks  # Check the selected accent marks.
            or "\u1cd0" <= char <= "\u1cff"  # Check Vedic Extensions code points.
            for char in candidate  # Examine each retained character.
        ):  # Record words that contain Vedic marks.
            record("retained_vedic_tokens", candidate)  # Save a retained Vedic example.

        return [candidate]  # Return the valid candidate as one word.

    # Recover words separated by punctuation.
    parts = [  # Split a candidate at selected internal punctuation.
        part  # Keep each non-empty segment.
        for part in internal_separator.split(candidate)  # Split on configured separators.
        if part  # Skip empty segments from repeated separators.
    ]  # Finish collecting possible word segments.

    if len(parts) > 1 and all(  # Recover only multiple segments that are all valid.
        valid_word(part) for part in parts  # Validate every split segment.
    ):  # Accept the split only when all segments pass.
        record("recovered_split_tokens", token)  # Record the recovered source token.
        stats["words_from_split_tokens"] += len(parts)  # Count the recovered words.
        return parts  # Return each valid segment as a separate word.

    record("removed_invalid_tokens", token)  # Record candidates that failed validation.
    return []  # Drop tokens that could not be safely recovered.


with (  # Open the normalized input and cleaned output together.
    input_path.open("r", encoding="utf-8") as source,  # Read JSONL as UTF-8.
    output_path.open(  # Create the cleaned text file.
        "w", encoding="utf-8", newline="\n"  # Write UTF-8 text with LF endings.
    ) as output,  # Keep the output handle available while processing.
):  # Close both files after corpus cleaning.
    for line in source:  # Process each normalized corpus record.
        row = json.loads(line)  # Parse the current JSON record.

        stats["documents"] += 1  # Count this input document.

        tokens = row["text"].split()  # Split normalized text into tokens.
        normalized_counts.update(tokens)  # Count all tokens before cleaning.

        cleaned = []  # Collect cleaned words for this document.

        for token in tokens:  # Clean each token independently.
            cleaned.extend(clean_token(token))  # Keep all words returned by cleaning.

        cleaned_counts.update(cleaned)  # Count this document's retained words.

        if cleaned:  # Check whether the document retained any words.
            output.write(" ".join(cleaned) + "\n\n")  # Write words and a blank separator.
        else:  # Track documents with no retained words.
            stats["empty_documents"] += 1  # Count the empty cleaned document.

        if stats["documents"] % 200 == 0:  # Report progress every two hundred records.
            print(  # Display the current document count.
                f"Processed {stats['documents']:,} records",  # Format progress with separators.
                flush=True,  # Show progress immediately.
            )  # Finish the progress message.


def summarize(counter):  # Build token totals and frequent-word metrics.
    tokens = sum(counter.values())  # Count all token occurrences.
    types = len(counter)  # Count distinct token forms.

    return {  # Return a compact summary of the token counter.
        "tokens": tokens,  # Report token occurrences.
        "types": types,  # Report distinct token forms.
        "type_token_ratio": types / tokens if tokens else 0,  # Avoid division by zero.
        "top_20": counter.most_common(20),  # Include the twenty most frequent tokens.
    }  # Finish the token summary.


results = {  # Assemble cleaning metrics and output metadata.
    "input": str(input_path),  # Record the normalized input path.
    "output": str(output_path),  # Record the cleaned output path.
    "version": "v2",  # Identify this cleaning pipeline version.
    "transformations": dict(stats),  # Include counts for each cleaning action.
    "normalized": summarize(normalized_counts),  # Summarize pre-cleaning tokens.
    "lexical_cleaned": summarize(cleaned_counts),  # Summarize retained tokens.
    "examples": examples,  # Include examples from each cleaning category.
    "output_bytes": output_path.stat().st_size,  # Report the cleaned file size.
    "sha256": hashlib.file_digest(  # Calculate the output file's SHA-256 digest.
        output_path.open("rb"), "sha256"  # Read output bytes for hashing.
    ).hexdigest(),  # Store the digest as a hexadecimal string.
    "encoding": "UTF-8",  # Record the output text encoding.
    "line_endings": "LF",  # Record the output newline convention.
}  # Finish the metrics object.

metrics_path.write_text(  # Save cleaning metrics as a JSON report.
    json.dumps(results, indent=2, ensure_ascii=False),  # Preserve readable Sanskrit JSON.
    encoding="utf-8",  # Write report text using UTF-8 encoding.
)  # Finish writing the metrics file.

print("\nV2 cleaning complete.")  # Confirm that V2 cleaning finished.
print(json.dumps(results["lexical_cleaned"], ensure_ascii=False))  # Show cleaned token metrics.
print(f"Metrics: {metrics_path}")  # Show where the metrics report was saved.
