"use client";

import { motion, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";

const EASE = [0.7, 0, 0.2, 1] as const;
const DURATION = 0.6;

/**
 * Reveals a result the way a blade cuts: a red hairline crosses the block
 * left to right and the text appears behind it. Remount (change `key`) to
 * replay for a new result.
 */
export function Cut({ children }: { children: ReactNode }) {
  const still = useReducedMotion();
  if (still) return <div>{children}</div>;

  return (
    <div className="relative">
      <motion.div
        initial={{ clipPath: "inset(-0.5em 100% -0.5em 0)" }}
        animate={{ clipPath: "inset(-0.5em 0% -0.5em 0)" }}
        transition={{ duration: DURATION, ease: EASE }}
      >
        {children}
      </motion.div>
      <motion.span
        aria-hidden
        className="pointer-events-none absolute -inset-y-2 w-px bg-rubric"
        initial={{ left: "0%", opacity: 1 }}
        animate={{ left: "100%", opacity: [1, 1, 0] }}
        transition={{ duration: DURATION, ease: EASE, opacity: { duration: DURATION + 0.15, times: [0, 0.85, 1] } }}
      />
    </div>
  );
}

/** A red hairline sweeping over its parent while something is being cut. */
export function Blade() {
  return <span aria-hidden className="pointer-events-none absolute inset-y-0 w-px bg-rubric motion-safe:animate-blade" />;
}
