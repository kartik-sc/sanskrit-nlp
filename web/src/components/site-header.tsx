"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { ThemeToggle } from "@/components/theme-toggle";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/", label: "Reader" },
  { href: "/research", label: "Research" },
] as const;

export function SiteHeader() {
  const pathname = usePathname();
  return (
    <header className="border-b border-rule">
      <div className="mx-auto flex max-w-[88rem] items-end justify-between gap-6 px-5 pt-5 pb-3 sm:px-8">
        <Link href="/" className="flex items-baseline gap-3" aria-label="Vākya, home">
          <span className="deva text-[1.75rem] leading-none">Vākya</span>
          <span className="deva rubric text-xl leading-none" aria-hidden>
            वाक्य
          </span>
          <span className="label hidden md:inline">Padaccheda / Sanskrit word segmentation</span>
        </Link>
        <nav className="flex items-baseline gap-5 sm:gap-7" aria-label="Main">
          {NAV.map(({ href, label }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "label py-1 decoration-2 underline-offset-[0.55rem] hover:text-foreground",
                  active && "text-foreground underline decoration-rubric",
                )}
              >
                {label}
              </Link>
            );
          })}
          <ThemeToggle />
        </nav>
      </div>
    </header>
  );
}
