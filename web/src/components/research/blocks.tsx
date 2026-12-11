import type { ReactNode } from "react";

import type { Example } from "@/lib/research";
import { SYSTEM_LABELS } from "@/lib/research";
import { cn } from "@/lib/utils";

export function Section({ id, index, title, lede, children }: { id: string; index: number; title: string; lede?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-6 border-t border-rule py-12 lg:grid lg:grid-cols-[15rem_minmax(0,1fr)] lg:gap-10">
      <header className="mb-8 lg:mb-0">
        <p className="num rubric text-sm">{String(index).padStart(2, "0")}</p>
        <h2 className="mt-1 text-2xl leading-tight font-semibold tracking-[-0.015em] lg:sticky lg:top-6">{title}</h2>
      </header>
      <div className="min-w-0 space-y-10">
        {lede && <div className="max-w-[68ch] text-[0.95rem] leading-relaxed [&_p+p]:mt-3">{lede}</div>}
        {children}
      </div>
    </section>
  );
}

export function Stat({ value, label, note }: { value: ReactNode; label: string; note?: string }) {
  return (
    <div className="border-t border-border pt-3">
      <p className="text-[2.1rem] leading-none font-medium tracking-[-0.03em] tabular-nums">{value}</p>
      <p className="mt-2 text-xs leading-snug text-muted-foreground">{label}</p>
      {note && <p className="num mt-1 text-[0.68rem] text-muted-foreground">{note}</p>}
    </div>
  );
}

export function StatGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-2 gap-x-6 gap-y-6 md:grid-cols-4">{children}</div>;
}

/** A figure: a label on a hairline, the content, an optional caption. */
export function Panel({ title, caption, children, className }: { title: string; caption?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <figure className={cn("min-w-0 border-t border-border pt-3", className)}>
      <p className="mb-4 text-sm font-medium">{title}</p>
      {children}
      {caption && <figcaption className="mt-3 max-w-[68ch] text-xs leading-relaxed text-muted-foreground">{caption}</figcaption>}
    </figure>
  );
}

const CASE_LABELS: Record<string, string> = {
  all_correct: "All three right",
  only_byt5: "Only ByT5 right",
  phase1_helps: "Phase I initialisation helps",
  all_wrong: "All three wrong",
};

/** A prediction with the words the gold split does not contain marked in red. */
function Prediction({ text, gold }: { text: string; gold: Set<string> }) {
  return (
    <span className="deva">
      {text.split(" ").map((w, i) => (
        <span key={i}>
          {i > 0 && " "}
          <span className={cn(!gold.has(w) && "rubric underline decoration-wavy decoration-1 underline-offset-4")}>{w}</span>
        </span>
      ))}
    </span>
  );
}

export function ExampleCard({ example }: { example: Example }) {
  const gold = new Set(example.target.split(" "));
  return (
    <article className="border-t border-border pt-3">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-sm font-medium">{CASE_LABELS[example.case] ?? example.case}</p>
        <p className="text-xs text-muted-foreground">{example.work}</p>
      </header>
      <dl className="mt-3 grid grid-cols-[6.5rem_minmax(0,1fr)] gap-x-4 gap-y-1 text-[1.1rem]">
        <dt className="pt-1.5 text-xs text-muted-foreground">Input</dt>
        <dd className="deva text-muted-foreground">{example.source}</dd>
        <dt className="pt-1.5 text-xs text-muted-foreground">Gold</dt>
        <dd className="deva">{example.target}</dd>
        {Object.entries(example.predictions).map(([model, prediction]) => (
          <div key={model} className="contents">
            <dt className="pt-1.5 text-xs text-muted-foreground">{SYSTEM_LABELS[model]?.replace(" init", "") ?? model}</dt>
            <dd>
              <Prediction text={prediction} gold={gold} />
            </dd>
          </div>
        ))}
      </dl>
    </article>
  );
}
