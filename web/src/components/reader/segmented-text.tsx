"use client";

import { motion, useReducedMotion } from "motion/react";

import type { AnnotatedWord, Member } from "@/lib/annotate";
import { cn } from "@/lib/utils";

export type Script = "deva" | "iast";

type Props = {
  words: AnnotatedWord[];
  script: Script;
  selected: string | null;
  onSelect: (member: Member) => void;
  disputed?: (word: AnnotatedWord) => boolean;
  size?: "lg" | "sm";
};

/**
 * The split line. Words start pressed together, as in the input, and spring
 * apart; restored characters are inked in red. Every compound member is its
 * own button.
 */
export function SegmentedText({ words, script, selected, onSelect, disputed, size = "lg" }: Props) {
  const still = useReducedMotion();

  return (
    <ul className={cn("flex flex-wrap items-baseline", size === "lg" ? "gap-x-[0.55em] gap-y-1" : "gap-x-[0.45em] gap-y-0.5")}>
      {words.map((annotated, i) => {
        const compound = annotated.members.length > 1;
        return (
          <motion.li
            key={`${i}-${annotated.word.text}`}
            initial={still ? false : { x: -Math.min(i, 14) * 7 }}
            animate={{ x: 0 }}
            transition={{ type: "spring", stiffness: 260, damping: 17, delay: 0.32 }}
            className={cn(
              "flex items-baseline",
              disputed?.(annotated) && "underline decoration-rubric decoration-wavy decoration-1 underline-offset-[0.35em]",
            )}
            title={compound ? "Compound: each member can be looked up" : undefined}
          >
            {annotated.members.map((member, j) => (
              <span key={j} className="flex items-baseline">
                {j > 0 && (
                  <span className="rubric px-px font-sans text-[0.7em]" aria-hidden>
                    -
                  </span>
                )}
                <MemberButton member={member} script={script} active={selected === member.text} size={size} onSelect={onSelect} />
              </span>
            ))}
          </motion.li>
        );
      })}
    </ul>
  );
}

function MemberButton({ member, script, active, size, onSelect }: {
  member: Member;
  script: Script;
  active: boolean;
  size: "lg" | "sm";
  onSelect: (member: Member) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onSelect(member)}
      aria-pressed={active}
      aria-label={`Look up ${member.iast}`}
      className={cn(
        "border-b-2 border-transparent px-[0.08em] hover:border-foreground",
        active && "border-rubric hover:border-rubric",
        script === "deva" ? "deva" : "font-sans",
        size === "lg"
          ? script === "deva" ? "text-[2rem] leading-[1.5]" : "text-[1.45rem] leading-[1.6]"
          : script === "deva" ? "text-[1.35rem] leading-[1.5]" : "text-[1.05rem] leading-[1.6]",
      )}
    >
      {script === "iast"
        ? member.iast
        : member.segments.map((s, k) =>
            s.restored ? (
              <span key={k} className="rubric motion-safe:animate-settle">
                {s.text}
              </span>
            ) : (
              s.text
            ),
          )}
    </button>
  );
}
