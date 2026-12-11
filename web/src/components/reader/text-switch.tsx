"use client";

import { useRef, type KeyboardEvent, type ReactNode } from "react";

import { cn } from "@/lib/utils";

export type SwitchOption<T extends string> = { value: T; label: ReactNode; disabled?: boolean; title?: string };

type Props<T extends string> = {
  label: string;
  value: T;
  options: readonly SwitchOption<T>[];
  onChange: (value: T) => void;
  className?: string;
};

/** A radio group drawn as words: the chosen one is ink, underlined in red. Arrow keys move the choice. */
export function TextSwitch<T extends string>({ label, value, options, onChange, className }: Props<T>) {
  const group = useRef<HTMLDivElement>(null);

  function onKeyDown(event: KeyboardEvent) {
    if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    const enabled = options.filter((o) => !o.disabled);
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : -1;
    const next = enabled[(enabled.findIndex((o) => o.value === value) + step + enabled.length) % enabled.length];
    if (!next) return;
    onChange(next.value);
    group.current?.querySelector<HTMLButtonElement>(`[data-value="${next.value}"]`)?.focus();
  }

  return (
    <div ref={group} role="radiogroup" aria-label={label} onKeyDown={onKeyDown} className={cn("flex flex-wrap items-baseline gap-x-4 gap-y-1", className)}>
      {options.map((option) => {
        const checked = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={checked}
            data-value={option.value}
            tabIndex={checked ? 0 : -1}
            disabled={option.disabled}
            title={option.title}
            onClick={() => onChange(option.value)}
            className={cn(
              "py-1 text-sm decoration-2 underline-offset-[0.4rem] hover:text-foreground disabled:cursor-not-allowed disabled:text-muted-foreground/60 disabled:line-through",
              checked ? "text-foreground underline decoration-rubric" : "text-muted-foreground",
            )}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}
