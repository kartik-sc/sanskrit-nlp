"use client";

import type { AlignmentSpan } from "@/lib/api";

const visible = (s: string) => s.replaceAll(" ", " · ");

/** Input struck through above, the model's rewrite in red below. */
function Rewrite({ span }: { span: AlignmentSpan }) {
  return (
    <span className="mx-[0.1em] inline-flex flex-col items-center align-bottom">
      <span className="text-[0.55em] leading-tight text-muted-foreground line-through decoration-1">{span.source || "∅"}</span>
      <span className="rubric motion-safe:animate-settle">{visible(span.target)}</span>
    </span>
  );
}

function Boundary({ target }: { target: string }) {
  const hyphen = target.includes("-");
  return (
    <span className="rubric mx-[0.12em] font-sans text-[0.75em]" title={hyphen ? "Compound boundary inserted" : "Word boundary inserted"}>
      {hyphen ? "-" : "·"}
    </span>
  );
}

export function SandhiView({ alignment }: { alignment: AlignmentSpan[] }) {
  const rewrites = alignment.filter((s) => s.kind === "rewrite").length;
  const boundaries = alignment.filter((s) => s.kind === "boundary").length;

  return (
    <figure>
      <p className="deva text-[2rem] leading-[2.4]">
        {alignment.map((span, i) => {
          if (span.kind === "same") return <span key={i}>{span.source}</span>;
          if (span.kind === "boundary") return <Boundary key={i} target={span.target} />;
          return <Rewrite key={i} span={span} />;
        })}
      </p>
      <figcaption className="mt-5 grid gap-1 font-mono text-[0.7rem] leading-relaxed text-muted-foreground">
        <span>
          <span className="rubric">{rewrites}</span> rewritten {rewrites === 1 ? "span" : "spans"}: input struck above, output in red
        </span>
        <span>
          <span className="rubric">{boundaries}</span> inserted {boundaries === 1 ? "boundary" : "boundaries"}: · word, - compound
        </span>
        <span>
          A grapheme-level diff of input and output. It shows what the model changed, not which sandhi rule explains it.
        </span>
      </figcaption>
    </figure>
  );
}
