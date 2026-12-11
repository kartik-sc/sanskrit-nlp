"use client";

import { SegmentedText, type Member, type Script } from "@/components/reader/segmented-text";
import type { CompareResult, Word } from "@/lib/api";
import { modelInfo } from "@/lib/models";

/** Words some model produced and another did not. */
function disputedWords(result: CompareResult): Set<string> {
  const sets = result.results.map((r) => new Set(r.words.map((w) => w.text)));
  const all = new Set(sets.flatMap((s) => [...s]));
  return new Set([...all].filter((w) => sets.some((s) => !s.has(w))));
}

type Props = {
  result: CompareResult;
  script: Script;
  selected: string | null;
  onSelect: (member: Member) => void;
};

export function CompareView({ result, script, selected, onSelect }: Props) {
  const disputed = disputedWords(result);
  const isDisputed = (w: Word) => disputed.has(w.text);
  const identical = new Set(result.results.map((r) => r.output)).size === 1;

  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">
        {identical ? (
          "All models produce the same split for this text."
        ) : (
          <>
            Words with a <span className="rounded-sm px-1 outline-2 outline-gold outline-dashed">dashed outline</span>{" "}
            are not produced by every model.
          </>
        )}
      </p>
      <ol className="divide-y divide-border rounded-xl border border-border bg-card/60">
        {result.results.map((r) => {
          const info = modelInfo(r.model);
          return (
            <li key={r.model} className="grid gap-3 p-4 sm:grid-cols-[11rem_1fr] sm:gap-6 sm:p-5">
              <div>
                <p className="flex items-center gap-2 text-sm font-medium">
                  <span className="size-2.5 rounded-full" style={{ background: info?.color }} aria-hidden />
                  {info?.short ?? r.model}
                </p>
                <p className="mt-1 text-xs text-muted-foreground">{info?.family}</p>
                <p className="mt-2 font-mono text-[0.7rem] text-muted-foreground tabular-nums">{r.latency_ms} ms</p>
              </div>
              <SegmentedText
                words={r.words}
                script={script}
                selected={selected}
                onSelect={onSelect}
                marked={isDisputed}
                size="sm"
              />
            </li>
          );
        })}
      </ol>
    </div>
  );
}
