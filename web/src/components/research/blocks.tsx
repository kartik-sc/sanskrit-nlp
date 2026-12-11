import type { ReactNode } from "react";

import type { Example } from "@/lib/research";
import { SYSTEM_LABELS } from "@/lib/research";
import { cn } from "@/lib/utils";

export function Section({ id, index, title, lede, children }: { id: string; index: number; title: string; lede?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-8 border-t border-border py-14 first:border-t-0 lg:grid lg:grid-cols-[13rem_minmax(0,1fr)] lg:gap-12">
      <header className="mb-8 lg:mb-0">
        <p className="font-mono text-xs text-primary">{String(index).padStart(2, "0")}</p>
        <h2 className="mt-1 font-display text-3xl leading-tight tracking-tight">{title}</h2>
      </header>
      <div className="min-w-0 space-y-8">
        {lede && <div className="max-w-3xl text-[0.95rem] leading-relaxed text-foreground/85 [&_p+p]:mt-3">{lede}</div>}
        {children}
      </div>
    </section>
  );
}

export function Stat({ value, label, note }: { value: ReactNode; label: string; note?: string }) {
  return (
    <div className="border-l border-border pl-4">
      <p className="font-display text-[2.1rem] leading-none tracking-tight">{value}</p>
      <p className="mt-2 text-xs text-muted-foreground">{label}</p>
      {note && <p className="mt-0.5 text-[0.7rem] text-muted-foreground/80">{note}</p>}
    </div>
  );
}

export function StatGrid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-2 gap-x-6 gap-y-8 md:grid-cols-4">{children}</div>;
}

export function Panel({ title, caption, children, className }: { title: string; caption?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <figure className={cn("rounded-xl border border-border bg-card/70 p-5", className)}>
      <p className="eyebrow mb-4">{title}</p>
      {children}
      {caption && <figcaption className="mt-3 text-xs leading-relaxed text-muted-foreground">{caption}</figcaption>}
    </figure>
  );
}

const CASE_LABELS: Record<string, string> = {
  all_correct: "All three right",
  only_byt5: "Only ByT5 right",
  phase1_helps: "Phase I initialisation helps",
  all_wrong: "All three wrong",
};

/** A prediction with words the gold split does not contain underlined. */
function Prediction({ text, gold }: { text: string; gold: Set<string> }) {
  return (
    <span className="deva">
      {text.split(" ").map((w, i) => (
        <span key={i}>
          {i > 0 && " "}
          <span className={cn(!gold.has(w) && "rounded-[3px] bg-destructive/10 text-destructive underline decoration-dotted underline-offset-4")}>{w}</span>
        </span>
      ))}
    </span>
  );
}

export function ExampleCard({ example }: { example: Example }) {
  const gold = new Set(example.target.split(" "));
  return (
    <article className="rounded-xl border border-border bg-card/70 p-5">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="eyebrow">{CASE_LABELS[example.case] ?? example.case}</p>
        <p className="text-xs text-muted-foreground italic">{example.work}</p>
      </header>
      <dl className="mt-3 grid grid-cols-[6.5rem_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-[1.05rem]">
        <dt className="pt-1 text-xs text-muted-foreground">Input</dt>
        <dd className="deva">{example.source}</dd>
        <dt className="pt-1 text-xs text-muted-foreground">Gold (DCS)</dt>
        <dd className="deva text-sage">{example.target}</dd>
        {Object.entries(example.predictions).map(([model, prediction]) => (
          <div key={model} className="contents">
            <dt className="pt-1 text-xs text-muted-foreground">{SYSTEM_LABELS[model]?.replace(" init", "") ?? model}</dt>
            <dd>
              <Prediction text={prediction} gold={gold} />
            </dd>
          </div>
        ))}
      </dl>
    </article>
  );
}
