"use client";

import { useTheme } from "next-themes";

// The theme is unknown during server rendering, so nothing rendered here may
// depend on it; the label switches through the `dark:` variant instead.
export function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <button
      type="button"
      aria-label="Toggle light and dark theme"
      onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
      className="label py-1 hover:text-foreground"
    >
      <span className="dark:hidden">Dark</span>
      <span className="hidden dark:inline">Light</span>
    </button>
  );
}
