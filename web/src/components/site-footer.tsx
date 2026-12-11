export function SiteFooter() {
  return (
    <footer className="border-t border-border/70">
      <div className="mx-auto flex max-w-7xl flex-col gap-2 px-5 py-6 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-8">
        <p>
          Vākya · Padaccheda — Sanskrit NLP, Phase II. Splits come from neural models and can be wrong.
        </p>
        <p>
          Data: Digital Corpus of Sanskrit (CC BY 4.0) · Monier-Williams 1899 via Cologne (CC BY-NC-SA 3.0)
        </p>
      </div>
    </footer>
  );
}
