"use client";

import { SegmentedText, type Script } from "@/components/reader/segmented-text";
import { annotate, type AnnotatedWord, type Member } from "@/lib/annotate";
import type { CompareResult } from "@/lib/api";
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
  const isDisputed = (w: AnnotatedWord) => disputed.has(w.word.text);
  const identical = new Set(result.results.map((r) => r.output)).size === 1;

  return (
    <div>
      <p className="font-mono text-[0.7rem] text-muted-foreground">
        {identical ? (
          "Every model gives the same split for this text."
        ) : (
          <>
            Words with a <span className="underline decoration-rubric decoration-wavy underline-offset-4">wavy red line</span> are
            not produced by every model.
          </>
        )}
      </p>
      <ol className="mt-4 border-t border-rule">
        {result.results.map((r) => {
          const info = modelInfo(r.model);
          return (
            <li key={r.model} className="grid gap-2 border-b border-border py-4 sm:grid-cols-[10rem_1fr] sm:gap-6">
              <div>
                <p className="label text-foreground">{info?.short ?? r.model}</p>
                <p className="num mt-1 text-[0.7rem] text-muted-foreground">{r.latency_ms} ms</p>
              </div>
              <SegmentedText words={annotate(r)} script={script} selected={selected} onSelect={onSelect} disputed={isDisputed} size="sm" />
            </li>
          );
        })}
        {result.failures?.map((f) => (
          <li key={f.model} className="grid gap-2 border-b border-border py-4 sm:grid-cols-[10rem_1fr] sm:gap-6">
            <p className="label text-foreground">{modelInfo(f.model)?.short ?? f.model}</p>
            <p className="text-sm text-destructive">{f.message}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}
