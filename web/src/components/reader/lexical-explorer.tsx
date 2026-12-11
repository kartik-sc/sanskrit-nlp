"use client";

import { useState } from "react";

import { useLookup } from "@/hooks/use-lookup";
import type { Member } from "@/lib/annotate";
import type { LemmaCandidate } from "@/lib/api";

const MW_PREVIEW = 3;

function Candidate({ candidate, total, rank }: { candidate: LemmaCandidate; total: number; rank: number }) {
  const [expanded, setExpanded] = useState(false);
  const share = total > 0 ? candidate.dcs_frequency / total : 0;
  const mw = expanded ? candidate.mw_definitions : candidate.mw_definitions.slice(0, MW_PREVIEW);

  return (
    <article className="border-t border-border py-5 first:border-t-0 first:pt-0">
      <header className="grid grid-cols-[2rem_1fr_auto] items-baseline gap-x-2">
        <span className="num text-xs text-muted-foreground">{String(rank).padStart(2, "0")}</span>
        <h3 className="flex flex-wrap items-baseline gap-x-2">
          <span className="deva text-[1.6rem] leading-tight">{candidate.lemma}</span>
          <span className="text-sm text-muted-foreground">{candidate.lemma_iast}</span>
        </h3>
        {candidate.grammar && <span className="num text-[0.7rem] text-muted-foreground">{candidate.grammar}</span>}
      </header>

      <div className="mt-3 ml-10">
        <div className="flex items-baseline justify-between font-mono text-[0.7rem] text-muted-foreground">
          <span>DCS frequency</span>
          <span className="tabular-nums">
            {candidate.dcs_frequency > 0 ? `${candidate.dcs_frequency} · ${Math.round(share * 100)}%` : "headword match only"}
          </span>
        </div>
        <div className="mt-1 h-px bg-border" aria-hidden>
          <div className="h-px bg-foreground" style={{ width: `${Math.max(share * 100, 1)}%` }} />
        </div>

        {candidate.dcs_glosses.length > 0 && (
          <section className="mt-4">
            <h4 className="label">DCS gloss</h4>
            <p className="mt-1 text-sm leading-relaxed">{candidate.dcs_glosses.slice(0, 8).join("; ")}</p>
          </section>
        )}

        {mw.length > 0 && (
          <section className="mt-4">
            <h4 className="label">Monier-Williams</h4>
            <ol className="mt-1 space-y-1.5 text-sm leading-relaxed">
              {mw.map((sense, i) => (
                <li key={i} className="grid grid-cols-[1.5rem_1fr]">
                  <span className="num pt-px text-[0.7rem] text-muted-foreground">{i + 1}</span>
                  <span>{sense}</span>
                </li>
              ))}
            </ol>
            {candidate.mw_definitions.length > MW_PREVIEW && (
              <button
                type="button"
                className="mt-2 ml-6 font-mono text-[0.7rem] text-muted-foreground underline underline-offset-4 hover:text-foreground"
                onClick={() => setExpanded((v) => !v)}
              >
                {expanded ? "fewer senses" : `all ${candidate.mw_definitions.length} senses`}
              </button>
            )}
          </section>
        )}
      </div>
    </article>
  );
}

export function LexicalExplorer({ member }: { member: Member | null }) {
  const lookup = useLookup(member?.text ?? null);

  return (
    <aside aria-live="polite" aria-label="Dictionary">
      <p className="label">Dictionary</p>

      {!member && (
        <div className="mt-6">
          <p className="deva text-[3.5rem] leading-none text-muted-foreground/30" aria-hidden>
            पद
          </p>
          <p className="mt-4 max-w-xs text-sm leading-relaxed text-muted-foreground">
            Select a word or a compound member in the output to see its possible lemmas, how often the Digital Corpus of
            Sanskrit gives each, and their dictionary senses.
          </p>
        </div>
      )}

      {member && (
        <div className="mt-4">
          <div className="border-b border-rule pb-4">
            <h2 className="deva text-[2.6rem] leading-tight">{member.text}</h2>
            <p className="text-muted-foreground">{member.iast}</p>
          </div>

          {lookup.status === "loading" && <p className="label mt-5 animate-pulse">Looking up</p>}
          {lookup.status === "error" && <p className="mt-5 text-sm text-destructive">{lookup.message}</p>}

          {lookup.status === "done" &&
            (lookup.result.candidates.length === 0 ? (
              <p className="mt-5 text-sm leading-relaxed text-muted-foreground">
                No dictionary entry for this form. It may be rare, a proper name, or a segmentation error.
              </p>
            ) : (
              <>
                <p className="mt-4 mb-5 font-mono text-[0.7rem] leading-relaxed text-muted-foreground">
                  {lookup.result.candidates.length === 1
                    ? "One possible lemma."
                    : `${lookup.result.candidates.length} possible lemmas, most frequent in DCS first.`}{" "}
                  Frequency is corpus evidence for this form, not a reading of this sentence.
                </p>
                {lookup.result.candidates.map((c, i) => (
                  <Candidate
                    key={`${c.lemma}-${c.lemma_id ?? i}`}
                    candidate={c}
                    rank={i + 1}
                    total={lookup.result.candidates.reduce((sum, x) => sum + x.dcs_frequency, 0)}
                  />
                ))}
              </>
            ))}
        </div>
      )}
    </aside>
  );
}
