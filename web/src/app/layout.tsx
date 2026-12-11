import type { Metadata } from "next";
import localFont from "next/font/local";

import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { ThemeProvider } from "@/components/theme-provider";
import "./globals.css";

// The fonts ship with the app (SIL OFL 1.1, licences beside the files), so a
// build or a visit needs no font CDN and works offline.
const grotesk = localFont({
  src: "./fonts/SchibstedGrotesk-Variable.woff2",
  variable: "--font-grotesk",
  weight: "400 900",
});
const plexMono = localFont({
  src: [
    { path: "./fonts/IBMPlexMono-Regular.woff2", weight: "400" },
    { path: "./fonts/IBMPlexMono-Medium.woff2", weight: "500" },
  ],
  variable: "--font-plex-mono",
});
const tiro = localFont({
  src: "./fonts/TiroDevanagariSanskrit-Regular.woff2",
  variable: "--font-tiro",
  weight: "400",
});

export const metadata: Metadata = {
  title: { default: "Vākya · Padaccheda", template: "%s · Vākya" },
  description:
    "A sentence-oriented Sanskrit reading tool: neural word segmentation (padaccheda), dictionary lookup and model comparison.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  const fonts = [grotesk, plexMono, tiro].map((f) => f.variable).join(" ");
  return (
    <html lang="en" className={`${fonts} h-full antialiased`} suppressHydrationWarning>
      <body className="flex min-h-full flex-col">
        <ThemeProvider attribute="class" defaultTheme="light" enableSystem disableTransitionOnChange>
          <SiteHeader />
          <main className="flex-1">{children}</main>
          <SiteFooter />
        </ThemeProvider>
      </body>
    </html>
  );
}
