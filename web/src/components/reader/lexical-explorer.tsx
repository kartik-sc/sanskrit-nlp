"use client";

import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useLookup } from "@/hooks/use-lookup";
import type { LemmaCandidate } from "@/lib/api";
import type { Member } from "@/components/reader/segmented-text";

const MW_PREVIEW = 3;

function Candidate({ candidate, total, rank }: { candidate: LemmaCandidate; total: number; rank: number }) {
  const [expanded, setExpanded] = useState(false);
  const share = total > 0 ? candidate.dcs_frequency / total : 0;
  const mw = expanded ? candidate.mw_definitions : candidate.mw_definitions.slice(0, MW_PREVIEW);

  return (
    <article className="space-y-3 border-t border-border/80 pt-4 first:border-t-0 first:pt-0">
      <header className="flex items-start justify-between gap-3">
        <div>
          <p className="eyebrow">Candidate {String(rank).padStart(2, "0")}</p>
          <h3 className="mt-1 flex items-baseline gap-2">
            <span className="deva text-2xl">{candidate.lemma}</span>
            <span className="text-sm text-muted-foreground italic">{candidate.lemma_iast}</span>
          </h3>
        </div>
        {candidate.grammar && (
          <Badge variant="outline" className="mt-5 font-mono text-[0.7rem]">
            {candidate.grammar}
          </Badge>
        )}
      </header>

      <div className="space-y-1.5">
        <div className="flex justify-between text-xs text-muted-foreground">
          <span>DCS frequency</span>
          <span className="font-mono tabular-nums">
            {candidate.dcs_frequency > 0 ? `${candidate.dcs_frequency} analyses · ${Math.round(share * 100)}%` : "headword match only"}
          </span>
        </div>
        <div className="h-1 overflow-hidden rounded-full bg-muted" aria-hidden>
          <div className="h-full rounded-full bg-sage" style={{ width: `${Math.max(share * 100, 2)}%` }} />
        </div>
      </div>

      {candidate.dcs_glosses.length > 0 && (
        <section>
          <h4 className="eyebrow mb-1">DCS gloss</h4>
          <p className="text-sm leading-relaxed">{candidate.dcs_glosses.slice(0, 8).join("; ")}</p>
        </section>
      )}

      {mw.length > 0 && (
        <section>
          <h4 className="eyebrow mb-1">Monier-Williams</h4>
          <ol className="space-y-1.5 text-sm leading-relaxed text-foreground/90">
            {mw.map((sense, i) => (
              <li key={i} className="border-l-2 border-gold/50 pl-3">
                {sense}
              </li>
            ))}
          </ol>
          {candidate.mw_definitions.length > MW_PREVIEW && (
            <Button variant="link" size="sm" className="h-auto px-0 text-xs" onClick={() => setExpanded((v) => !v)}>
              {expanded ? "Show fewer senses" : `Show all ${candidate.mw_definitions.length} senses`}
            </Button>
          )}
        </section>
      )}
    </article>
  );
}

export function LexicalExplorer({ member }: { member: Member | null }) {
  const lookup = useLookup(member?.text ?? null);

  return (
    <aside aria-live="polite" className="rounded-xl border border-border bg-card/80 p-5 shadow-[0_1px_0_rgba(53,42,35,0.04)] sm:p-6">
      <p className="eyebrow">Lexical explorer</p>

      {!member && (
        <div className="py-10 text-center">
          <p className="deva text-4xl text-muted-foreground/40">पद</p>
          <p className="mt-3 text-sm text-muted-foreground">
            Select any word or compound member to see its possible lemmas and dictionary senses.
          </p>
        </div>
      )}

      {member && (
        <div className="mt-3 space-y-5">
          <div className="border-b border-border pb-4">
            <h2 className="deva text-[2.4rem] leading-tight">{member.text}</h2>
            <p className="font-sans text-muted-foreground italic">{member.iast}</p>
          </div>

          {lookup.status === "loading" && (
            <div className="space-y-3">
              <Skeleton className="h-6 w-1/2" />
              <Skeleton className="h-3 w-full" />
              <Skeleton className="h-16 w-full" />
            </div>
          )}

          {lookup.status === "error" && <p className="text-sm text-destructive">{lookup.message}</p>}

          {lookup.status === "done" &&
            (lookup.result.candidates.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                No dictionary entry for this form. It may be rare, a proper name, or a segmentation error.
              </p>
            ) : (
              <>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  {lookup.result.candidates.length === 1
                    ? "One possible lemma."
                    : `${lookup.result.candidates.length} possible lemmas, ordered by DCS frequency.`}{" "}
                  Frequency counts how often the corpus analyses this form as each lemma — it is not a reading of this
                  verse.
                </p>
                <div className="space-y-5">
                  {lookup.result.candidates.map((c, i) => (
                    <Candidate
                      key={`${c.lemma}-${c.lemma_id ?? i}`}
                      candidate={c}
                      rank={i + 1}
                      total={lookup.result.candidates.reduce((sum, x) => sum + x.dcs_frequency, 0)}
                    />
                  ))}
                </div>
              </>
            ))}
        </div>
      )}
    </aside>
  );
}
