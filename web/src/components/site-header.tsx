"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { ThemeToggle } from "@/components/theme-toggle";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/", label: "Reader", short: "Reader" },
  { href: "/research", label: "Research Lab", short: "Research" },
] as const;

export function SiteHeader() {
  const pathname = usePathname();
  return (
    <header className="border-b border-border/70">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-6 px-5 py-4 sm:px-8">
        <Link href="/" className="group flex items-baseline gap-3" aria-label="Vākya home">
          <span className="font-display text-[1.9rem] leading-none tracking-tight italic">Vākya</span>
          <span className="deva text-lg leading-none text-primary" aria-hidden>
            वाक्य
          </span>
          <span className="eyebrow hidden md:inline">Padaccheda · Sanskrit word segmentation</span>
        </Link>
        <nav className="flex items-center gap-1" aria-label="Main">
          {NAV.map(({ href, label, short }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "relative rounded-md px-2.5 py-1.5 text-sm whitespace-nowrap transition-colors hover:text-foreground sm:px-3",
                  active ? "text-foreground" : "text-muted-foreground",
                )}
              >
                <span className="sm:hidden">{short}</span>
                <span className="hidden sm:inline">{label}</span>
                {active && <span className="absolute inset-x-3 -bottom-4.25 h-px bg-primary" />}
              </Link>
            );
          })}
          <ThemeToggle />
        </nav>
      </div>
    </header>
  );
}
