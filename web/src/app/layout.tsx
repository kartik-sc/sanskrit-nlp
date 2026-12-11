import type { Metadata } from "next";
import { Geist, Geist_Mono, Instrument_Serif, Noto_Serif_Devanagari } from "next/font/google";

import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { ThemeProvider } from "@/components/theme-provider";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

const geist = Geist({ variable: "--font-geist", subsets: ["latin", "latin-ext"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });
const instrument = Instrument_Serif({
  variable: "--font-instrument",
  weight: "400",
  style: ["normal", "italic"],
  subsets: ["latin", "latin-ext"],
});
const notoDeva = Noto_Serif_Devanagari({
  variable: "--font-noto-deva",
  weight: ["400", "500", "600"],
  subsets: ["devanagari"],
});

export const metadata: Metadata = {
  title: { default: "Vākya · Padaccheda", template: "%s · Vākya" },
  description:
    "A sentence-oriented Sanskrit reading tool: neural word segmentation (padaccheda), dictionary lookup and model comparison.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  const fonts = [geist, geistMono, instrument, notoDeva].map((f) => f.variable).join(" ");
  return (
    <html lang="en" className={`${fonts} h-full antialiased`} suppressHydrationWarning>
      <body className="flex min-h-full flex-col">
        <ThemeProvider attribute="class" defaultTheme="light" enableSystem disableTransitionOnChange>
          <TooltipProvider delayDuration={200}>
            <SiteHeader />
            <main className="flex-1">{children}</main>
            <SiteFooter />
          </TooltipProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
