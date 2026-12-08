
import argparse  # Read command-line profiling options.
import json  # Load JSONL records and write profile metrics.
import unicodedata  # Classify Unicode character categories.
from pathlib import Path  # Handle input and output paths.
from collections import Counter  # Count tokens and character classes.

import regex  # Match Unicode scripts and character properties.


parser = argparse.ArgumentParser(  # Configure the corpus profiler CLI.
    description="Profile Sanskrit corpus quality"  # Describe this command.
)  # Finish creating the argument parser.

parser.add_argument(  # Add the source JSONL option.
    "--input",  # Name the input-path flag.
    default="data/raw/working_1m.jsonl"  # Use the working corpus by default.
)  # Finish registering the input option.

parser.add_argument(  # Add the profile output option.
    "--output",  # Name the output-path flag.
    default="results/metrics/working_1m_profile.json"  # Set the default report.
)  # Finish registering the output option.

args = parser.parse_args()  # Read the supplied command-line arguments.

input_path = Path(args.input)  # Resolve the selected input file path.
output_path = Path(args.output)  # Resolve the profile report path.

output_path.parent.mkdir(parents=True, exist_ok=True)  # Create the report folder.


# Unicode patterns
devanagari = regex.compile(r"\p{Script=Devanagari}")  # Match Devanagari characters.
latin = regex.compile(r"\p{Script=Latin}")  # Match Latin-script characters.
number = regex.compile(r"\p{N}")  # Match any Unicode number.
punctuation = regex.compile(r"^\p{P}+$")  # Match punctuation-only tokens.
numeric_token = regex.compile(r"^\p{N}+$")  # Match number-only tokens.


# Statistics
documents = 0  # Count corpus records.
total_tokens = 0  # Count whitespace-separated tokens.

token_counts = Counter()  # Count each distinct token.
character_counts = Counter()  # Count each character category.
noise_counts = Counter()  # Count tokens flagged as potential noise.
punctuation_counts = Counter()  # Count individual punctuation marks.

source_stats = {}  # Track document and token counts by source.

seen_texts = set()  # Remember text already encountered.
seen_ids = set()  # Remember document IDs already encountered.

duplicate_texts = 0  # Count repeated document text.
duplicate_ids = 0  # Count repeated document IDs.

examples = {}  # Keep a sample of each noise category.


def record_noise(category, token):  # Count a noise flag and save an example.
    noise_counts[category] += 1  # Increment this category's token count.

    if category not in examples:  # Initialize the category's sample list.
        examples[category] = []  # Start collecting examples for this category.

    if (  # Keep samples limited and distinct.
        len(examples[category]) < 20  # Cap examples at twenty per category.
        and token not in examples[category]  # Avoid repeating an example.
    ):  # Add a new example only when both limits allow it.
        examples[category].append(token)  # Save the token as a noise example.


with input_path.open("r", encoding="utf-8") as file:  # Read corpus records as UTF-8.

    for line in file:  # Process each JSONL record.
        row = json.loads(line)  # Parse the current JSON object.

        text = row["text"]  # Read the record's normalized text.
        doc_id = row["doc_id"]  # Read the record's stable document ID.
        source = row.get("type") or "unknown"  # Use a fallback source label.

        documents += 1  # Include this record in the document total.

        if doc_id in seen_ids:  # Check whether this ID appeared earlier.
            duplicate_ids += 1  # Count the repeated document ID.

        seen_ids.add(doc_id)  # Track this ID for later duplicate checks.

        if text in seen_texts:  # Check whether this text appeared earlier.
            duplicate_texts += 1  # Count the repeated document text.

        seen_texts.add(text)  # Track this text for later duplicate checks.

        tokens = text.split()  # Split the text into whitespace-delimited tokens.
        total_tokens += len(tokens)  # Add this record's token count.

        if source not in source_stats:  # Check whether this source is new.
            source_stats[source] = Counter()  # Start counters for this source.

        source_stats[source]["documents"] += 1  # Count this source document.
        source_stats[source]["tokens"] += len(tokens)  # Count source tokens.

        token_counts.update(tokens)  # Update overall token frequencies.

        # Character-level profiling
        for char in text:  # Classify each Unicode code point in the text.

            if char.isspace():  # Identify spaces and other whitespace.
                category = "whitespace"  # Label this character as whitespace.

            elif number.fullmatch(char):  # Check for Unicode numeric characters.
                category = "numeric"  # Label this character as numeric.

            elif devanagari.fullmatch(char):  # Check for Devanagari script.
                category = "devanagari"  # Label this character as Devanagari.

            elif latin.fullmatch(char):  # Check for Latin script.
                category = "latin"  # Label this character as Latin.

            elif unicodedata.category(char).startswith("P"):  # Check Unicode punctuation.
                category = "punctuation"  # Label this character as punctuation.

            elif unicodedata.category(char).startswith("C"):  # Check control and format codes.
                category = "control_or_format"  # Label control or format characters.

            else:  # Handle characters outside the named groups.
                category = "other"  # Label the remaining character types.

            character_counts[category] += 1  # Count this character category.

            if unicodedata.category(char).startswith("P"):  # Count punctuation marks.
                punctuation_counts[char] += 1  # Record this exact mark.

        # Token-level profiling
        for token in tokens:  # Inspect each token for likely noise.

            has_dev = bool(devanagari.search(token))  # Check for Devanagari content.
            has_latin = bool(latin.search(token))  # Check for Latin content.

            if numeric_token.fullmatch(token):  # Check if the token is only numbers.
                record_noise("numeric_only", token)  # Record numeric-only noise.

            if punctuation.fullmatch(token):  # Check if the token is only punctuation.
                record_noise("punctuation_only", token)  # Record punctuation-only noise.

            if has_latin:  # Flag tokens containing Latin characters.
                record_noise("contains_latin", token)  # Save a Latin-token example.
                source_stats[source]["latin_tokens"] += 1  # Count Latin tokens by source.

            if has_dev and has_latin:  # Detect mixed Devanagari and Latin tokens.
                record_noise("mixed_devanagari_latin", token)  # Record mixed-script noise.

            if not has_dev:  # Flag tokens without Devanagari characters.
                record_noise("no_devanagari", token)  # Record missing-script noise.

            if number.search(token):  # Check whether a token contains any number.
                record_noise("contains_number", token)  # Record tokens with numbers.


total_characters = sum(character_counts.values())  # Add all character categories.

results = {  # Assemble the complete corpus profile.
    "input": str(input_path),  # Store the source file path.
    "documents": documents,  # Store the number of records.
    "total_tokens": total_tokens,  # Store the total token count.
    "unique_types": len(token_counts),  # Store the distinct token count.

    "type_token_ratio": (  # Compute vocabulary size per token.
        len(token_counts) / total_tokens  # Divide unique types by total tokens.
        if total_tokens else 0  # Avoid division by zero for an empty corpus.
    ),  # Finish the type-token ratio value.

    "duplicate_document_ids": duplicate_ids,  # Store duplicate ID count.
    "duplicate_text_records": duplicate_texts,  # Store duplicate text count.

    "total_code_points": total_characters,  # Store the Unicode code-point count.

    "character_distribution": {  # Report counts and percentages by character class.
        key: {  # Build one entry for each character category.
            "count": value,  # Store the category's character count.
            "percentage": round(  # Calculate its share of all code points.
                value / total_characters * 100, 4  # Express the share as a percentage.
            ) if total_characters else 0  # Handle an empty character stream.
        }  # Finish this character category's report.
        for key, value in character_counts.items()  # Include all observed categories.
    },  # Finish the character distribution report.

    "noise_categories": {  # Report frequency of each detected noise type.
        key: {  # Build one entry for each noise category.
            "count": value,  # Store the category's token count.
            "percentage": round(  # Calculate its share of all tokens.
                value / total_tokens * 100, 4  # Express the share as a percentage.
            ) if total_tokens else 0  # Handle a corpus with no tokens.
        }  # Finish this noise category's report.
        for key, value in noise_counts.items()  # Include all observed noise types.
    },  # Finish the noise category report.

    "punctuation_frequencies": dict(  # Report the most common punctuation marks.
        punctuation_counts.most_common(30)  # Keep the thirty most frequent marks.
    ),  # Convert those frequencies to a JSON-ready mapping.

    "source_statistics": {  # Report document and token counts by source.
        key: dict(value)  # Convert each source counter to a plain mapping.
        for key, value in source_stats.items()  # Include every observed source.
    },  # Finish the source-level statistics.

    "most_frequent_tokens": token_counts.most_common(30),  # Keep the top thirty tokens.

    "noise_examples": examples,  # Include distinct sample tokens for each noise type.
}  # Finish the corpus profile object.


output_path.write_text(  # Save the profile report as JSON text.
    json.dumps(  # Serialize the results object.
        results,  # Write every computed profile metric.
        indent=2,  # Format JSON with readable indentation.
        ensure_ascii=False  # Preserve Sanskrit characters in the report.
    ),  # Finish JSON serialization.
    encoding="utf-8"  # Write the report using UTF-8 encoding.
)  # Finish writing the output file.

print("Corpus profiling complete.")  # Confirm that corpus profiling finished.
print(f"Documents: {documents:,}")  # Display the processed document count.
print(f"Tokens: {total_tokens:,}")  # Display the total token count.
print(f"Unique types: {len(token_counts):,}")  # Display vocabulary size.
print(f"TTR: {results['type_token_ratio']:.4f}")  # Display the type-token ratio.
print(f"Duplicate IDs: {duplicate_ids:,}")  # Display repeated document IDs.
print(f"Duplicate texts: {duplicate_texts:,}")  # Display repeated document text.
print(f"Results saved to: {output_path}")  # Show where the profile was saved.
