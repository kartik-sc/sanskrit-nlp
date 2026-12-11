"use client";

import { motion, useReducedMotion } from "motion/react";

import type { AlignmentSpan } from "@/lib/api";

const visible = (s: string) => s.replaceAll(" ", " · ");

function Rewrite({ span, index }: { span: AlignmentSpan; index: number }) {
  const reduceMotion = useReducedMotion();
  return (
    <span className="mx-0.5 inline-flex flex-col items-center align-bottom">
      <span className="text-[0.95rem] leading-tight text-muted-foreground line-through decoration-muted-foreground/50">
        {span.source || "∅"}
      </span>
      <motion.span
        initial={reduceMotion ? false : { opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45, delay: 0.15 + index * 0.06, ease: [0.22, 1, 0.36, 1] }}
        className="rounded-[4px] bg-seam px-1 text-primary"
      >
        {visible(span.target)}
      </motion.span>
    </span>
  );
}

function Boundary({ target }: { target: string }) {
  const hyphen = target.includes("-");
  return (
    <span
      className="mx-0.5 inline-block translate-y-[-0.1em] font-sans text-lg font-semibold text-gold"
      title={hyphen ? "Compound boundary inserted" : "Word boundary inserted"}
    >
      {hyphen ? "-" : "·"}
    </span>
  );
}

export function SandhiView({ alignment }: { alignment: AlignmentSpan[] }) {
  const rewrites = alignment.filter((s) => s.kind === "rewrite");
  const boundaries = alignment.filter((s) => s.kind === "boundary");
  let rewriteIndex = 0;

  return (
    <figure className="space-y-5">
      <p className="deva text-[1.65rem] leading-[2.6]">
        {alignment.map((span, i) => {
          if (span.kind === "same") return <span key={i}>{span.source}</span>;
          if (span.kind === "boundary") return <Boundary key={i} target={span.target} />;
          return <Rewrite key={i} span={span} index={rewriteIndex++} />;
        })}
      </p>
      <figcaption className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
        <span className="flex items-center gap-2">
          <span className="deva rounded-[3px] bg-seam px-1 text-primary">अ</span>
          {rewrites.length} rewritten {rewrites.length === 1 ? "span" : "spans"} (input struck above, output below)
        </span>
        <span className="flex items-center gap-2">
          <span className="font-semibold text-gold">· -</span>
          {boundaries.length} inserted {boundaries.length === 1 ? "boundary" : "boundaries"} (word · compound)
        </span>
        <span className="basis-full">
          A grapheme-level diff between input and output: it shows what the model changed, not which sandhi rule
          explains the change.
        </span>
      </figcaption>
    </figure>
  );
}
