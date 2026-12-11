"use client";

import { motion, useReducedMotion } from "motion/react";

import type { Word } from "@/lib/api";
import { cn } from "@/lib/utils";

export type Script = "deva" | "iast";
export type Member = { text: string; iast: string };

/** Compound members, in both scripts. Transliteration keeps hyphens, so the parts line up. */
export function membersOf(word: Word): Member[] {
  const texts = word.text.split("-");
  const iasts = word.iast.split("-");
  return texts.map((text, i) => ({ text, iast: iasts[i] ?? text }));
}

type Props = {
  words: Word[];
  script: Script;
  selected: string | null;
  onSelect: (member: Member) => void;
  marked?: (word: Word) => boolean;
  size?: "lg" | "sm";
  animate?: boolean;
};

export function SegmentedText({ words, script, selected, onSelect, marked, size = "lg", animate = true }: Props) {
  const reduceMotion = useReducedMotion();
  const play = animate && !reduceMotion;

  return (
    <ul className={cn("flex flex-wrap items-baseline", size === "lg" ? "gap-x-2 gap-y-3" : "gap-x-1.5 gap-y-2")}>
      {words.map((word, i) => {
        const members = membersOf(word);
        const compound = members.length > 1;
        return (
          <motion.li
            key={`${i}-${word.text}`}
            initial={play ? { opacity: 0, y: 8, filter: "blur(3px)" } : false}
            animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            transition={{ duration: 0.35, delay: play ? Math.min(i * 0.035, 0.8) : 0, ease: [0.22, 1, 0.36, 1] }}
            className={cn(
              "flex items-baseline rounded-md",
              compound && "bg-secondary/70 px-1 ring-1 ring-border/80 ring-inset",
              marked?.(word) && "outline-2 outline-offset-2 outline-gold outline-dashed",
            )}
            title={compound ? "Compound: each member can be looked up" : undefined}
          >
            {members.map((member, j) => (
              <span key={j} className="flex items-baseline">
                {j > 0 && (
                  <span className="px-px text-gold" aria-hidden>
                    -
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => onSelect(member)}
                  aria-pressed={selected === member.text}
                  aria-label={`Look up ${member.iast}`}
                  className={cn(
                    "rounded-[5px] px-1.5 transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    "hover:bg-accent hover:text-accent-foreground",
                    selected === member.text && "bg-primary text-primary-foreground hover:bg-primary hover:text-primary-foreground",
                    script === "deva" ? "deva" : "font-sans italic",
                    size === "lg"
                      ? script === "deva"
                        ? "text-[1.7rem]"
                        : "text-[1.3rem] leading-relaxed"
                      : script === "deva"
                        ? "text-xl"
                        : "text-base leading-relaxed",
                  )}
                >
                  {script === "deva" ? member.text : member.iast}
                </button>
              </span>
            ))}
          </motion.li>
        );
      })}
    </ul>
  );
}
