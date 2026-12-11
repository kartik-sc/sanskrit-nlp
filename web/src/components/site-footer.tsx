export function SiteFooter() {
  return (
    <footer className="border-t border-rule">
      <div className="mx-auto grid max-w-[88rem] gap-2 px-5 py-5 font-mono text-[0.7rem] leading-relaxed text-muted-foreground sm:grid-cols-2 sm:px-8">
        <p>Vākya / Padaccheda. Sanskrit NLP, Phase II. Splits come from neural models and can be wrong.</p>
        <p className="sm:text-right">
          Digital Corpus of Sanskrit, CC BY 4.0. Monier-Williams 1899 via Cologne, CC BY-NC-SA 3.0.
        </p>
      </div>
    </footer>
  );
}
