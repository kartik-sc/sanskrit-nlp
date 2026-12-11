import type { AlignmentSpan, SplitResult, Word } from "@/lib/api";

/** A run of characters that the model either kept from the input or wrote itself. */
export type Segment = { text: string; restored: boolean };
export type Member = { text: string; iast: string; segments: Segment[] };
export type AnnotatedWord = { word: Word; members: Member[] };

/** One flag per output character: true inside a span the model rewrote. */
function restoredFlags(alignment: AlignmentSpan[]): boolean[] {
  return alignment.flatMap((span) => Array.from(span.target, () => span.kind === "rewrite"));
}

function segmentsOf(chars: string[], flags: boolean[]): Segment[] {
  const segments: Segment[] = [];
  chars.forEach((char, i) => {
    const last = segments.at(-1);
    if (last && last.restored === flags[i]) last.text += char;
    else segments.push({ text: char, restored: flags[i] });
  });
  return segments;
}

/**
 * Words and compound members of a split, each with the characters the model
 * restored marked. Words are found in the output in order (punctuation in the
 * output is skipped); if the alignment does not cover the output, nothing is
 * marked rather than marking the wrong letters.
 */
export function annotate(result: Pick<SplitResult, "output" | "words" | "alignment">): AnnotatedWord[] {
  const chars = Array.from(result.output);
  const flags = restoredFlags(result.alignment);
  const usable = flags.length === chars.length;

  let cursor = 0;
  return result.words.map((word) => {
    const length = Array.from(word.text).length;
    let start = cursor;
    while (start + length <= chars.length && chars.slice(start, start + length).join("") !== word.text) start++;
    const found = start + length <= chars.length;
    if (found) cursor = start + length;

    const iasts = word.iast.split("-");
    let offset = found ? start : -1;
    const members = word.text.split("-").map((text, i) => {
      const memberChars = Array.from(text);
      const memberFlags = usable && offset >= 0 ? flags.slice(offset, offset + memberChars.length) : memberChars.map(() => false);
      if (offset >= 0) offset += memberChars.length + 1; // the hyphen
      return { text, iast: iasts[i] ?? text, segments: segmentsOf(memberChars, memberFlags) };
    });
    return { word, members };
  });
}
