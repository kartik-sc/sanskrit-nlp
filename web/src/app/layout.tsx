import type { Metadata } from "next";
import { IBM_Plex_Mono, Schibsted_Grotesk, Tiro_Devanagari_Sanskrit } from "next/font/google";

import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { ThemeProvider } from "@/components/theme-provider";
import "./globals.css";

const grotesk = Schibsted_Grotesk({ variable: "--font-grotesk", subsets: ["latin", "latin-ext"] });
const plexMono = IBM_Plex_Mono({ variable: "--font-plex-mono", weight: ["400", "500"], subsets: ["latin", "latin-ext"] });
const tiro = Tiro_Devanagari_Sanskrit({
  variable: "--font-tiro",
  weight: "400",
  subsets: ["devanagari", "latin", "latin-ext"],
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
