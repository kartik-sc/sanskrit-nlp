import type { Metadata } from "next";
import Link from "next/link";

import { ExampleCard, Panel, Section, Stat, StatGrid } from "@/components/research/blocks";
import {
  CoverageChart,
  ErrorChart,
  LanguageModelChart,
  LengthChart,
  MemberF1Chart,
  RankFrequencyChart,
  TrainingChart,
} from "@/components/research/charts";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { MODELS } from "@/lib/models";
import { compact, f3, HOSTED, int, modelRoles, pct, research, row, run, SYSTEM_LABELS } from "@/lib/research";
import { cn } from "@/lib/utils";

export const metadata: Metadata = { title: "Research Lab" };

const SECTIONS = [
  ["problem", "Problem"],
  ["data", "Dataset & method"],
  ["phase1", "Phase I corpus"],
  ["models", "Architectures"],
  ["training", "Training"],
  ["evaluation", "Evaluation"],
  ["errors", "Error analysis"],
  ["lexicon", "Dictionary & retrieval"],
] as const;

const ARCHITECTURE: Record<string, string[]> = {
  byt5: [
    "Encoder-decoder Transformer over raw UTF-8 bytes (no tokenizer, so no Devanagari vocabulary gaps).",
    "Fine-tuned from google/byt5-small with Adafactor, warm-up and cosine decay, bf16 and gradient checkpointing on an 8 GB GPU.",
  ],
  "lstm-phase1": [
    "2-layer bidirectional character LSTM encoder, LSTM decoder with Luong attention, greedy decoding.",
    "Character embedding and the forward direction of encoder layer 0 are copied from the Phase I character language model.",
  ],
  "lstm-random": [
    "Identical network and training data, randomly initialised.",
    "The control that isolates what the Phase I corpus contributes.",
  ],
};

export default function ResearchPage() {
  const { dataset, phase1, language_model: lm, evaluation, errors, lexicon, retrieval, provenance } = research;
  const byt5 = row("byt5");
  const phase1Lstm = row("lstm-phase1");
  const randomLstm = row("lstm-random");
  const identity = row("identity");
  const gain = evaluation.seeds.find((s) => s.system === "phase1-gain");
  const long = (system: string) => evaluation.by_length.find((r) => r.system === system && r.length === ">100");
  const illustration = errors.examples.find((e) => e.case === "all_correct");
  const kept = dataset.filtering.kept;
  const lexiconStats = lexicon.test_coverage;
  const byt5Errors = errors.error_classes.byt5;
  const halfCoverage = phase1.coverage.find((c) => c.coverage === 0.5);
  const roles = modelRoles();

  return (
    <div className="mx-auto max-w-[88rem] px-5 pb-10 sm:px-8">
      <header className="grid gap-8 py-10 lg:grid-cols-[15rem_minmax(0,1fr)] lg:gap-10">
        <h1 className="text-[2rem] leading-[1.08] font-semibold tracking-[-0.02em]">How the splitter was built and measured.</h1>
        <div>
          <p className="max-w-[60ch] text-[0.95rem] leading-relaxed text-muted-foreground">
            Padaccheda, Phase II of the project: data, models, evaluation and errors.
          </p>
          <nav aria-label="Sections" className="mt-6 grid grid-cols-2 gap-x-6 border-t border-border sm:grid-cols-4">
            {SECTIONS.map(([id, label], i) => (
              <Link key={id} href={`#${id}`} className="flex items-baseline gap-2 border-b border-border py-2 text-sm text-muted-foreground hover:text-foreground">
                <span className="num rubric text-[0.7rem]">{String(i + 1).padStart(2, "0")}</span>
                {label}
              </Link>
            ))}
          </nav>
        </div>
      </header>

      <div>
        <Section
          id="problem"
          index={1}
          title="Problem"
          lede={
            <>
              <p>
                Written Sanskrit fuses neighbouring words through <em>sandhi</em>: sounds at word boundaries merge, so a
                line is often one unbroken string. Before a reader, or any NLP tool, can look a word up, the line has to be
                cut back into words and the merged sounds restored. That is <em>padaccheda</em>, “cutting into words”.
              </p>
              <p>
                Compounds add a second layer: their members are written together. Here they are split too, with members
                joined by a hyphen, and scored both as whole words and member by member.
              </p>
            </>
          }
        >
          {illustration && (
            <Panel title="A held-out line" caption={`From the test split: ${illustration.work}, a work no model trained on.`}>
              <p className="deva text-[1.6rem] text-muted-foreground">{illustration.source}</p>
              <p className="label rubric my-1">padaccheda</p>
              <p className="deva text-[1.6rem]">{illustration.target}</p>
            </Panel>
          )}
          <StatGrid>
            <Stat value={f3(byt5.member_f1)} label="Member F1, most accurate model (ByT5)" note={`identity baseline ${f3(identity.member_f1)}`} />
            <Stat value={pct(byt5.exact_match)} label="Lines split exactly right" />
            <Stat value={pct(byt5.char_error_rate)} label="Character error rate" note={`identity ${pct(identity.char_error_rate)}`} />
            <Stat value={int(byt5.lines)} label="Test lines, from works never seen in training" />
          </StatGrid>
        </Section>

        <Section
          id="data"
          index={2}
          title="Dataset & method"
          lede={
            <>
              <p>
                Training pairs come from the Digital Corpus of Sanskrit (revision{" "}
                <code className="font-mono text-xs">{provenance.dcs_revision.slice(0, 7)}</code>): each sentence&apos;s
                sandhied text is aligned with its analysed word forms. Vedic texts are excluded ({int(dataset.filtering.excluded_time_slot)}{" "}
                sentences), as are lines over 256 characters and lines that do not transliterate cleanly, leaving{" "}
                {int(kept)} pairs.
              </p>
              <p>
                The split is by <strong>work</strong>, not by sentence, so the test set measures generalisation to texts
                the models never saw. Duplicates are removed across splits (seed {provenance.split_seed}). Models are scored
                with an order-preserving word alignment (precision, recall, F1 over words and over compound members),
                exact line match and character error rate.
              </p>
            </>
          }
        >
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Split</TableHead>
                <TableHead className="text-right">Sentences</TableHead>
                <TableHead className="text-right">Works</TableHead>
                <TableHead className="text-right">Words</TableHead>
                <TableHead className="text-right">Words + members</TableHead>
                <TableHead className="text-right">Already split</TableHead>
                <TableHead className="text-right">Mean chars</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody className="font-mono text-xs tabular-nums">
              {(["train", "val", "test"] as const).map((s) => {
                const split = dataset.splits[s];
                return (
                  <TableRow key={s}>
                    <TableCell className="font-sans text-sm">{s}</TableCell>
                    <TableCell className="text-right">{int(split.sentences)}</TableCell>
                    <TableCell className="text-right">{split.works}</TableCell>
                    <TableCell className="text-right">{int(split.words)}</TableCell>
                    <TableCell className="text-right">{int(split.words_and_compound_members)}</TableCell>
                    <TableCell className="text-right">{int(split.identity_lines)}</TableCell>
                    <TableCell className="text-right">{split.mean_source_chars}</TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
          <p className="text-xs text-muted-foreground">
            Models train on a 50,000-pair sample of the training split; evaluation uses a fixed {int(byt5.lines)}-line sample
            of the test split. “Already split” lines need no change at all.
          </p>
        </Section>

        <Section
          id="phase1"
          index={3}
          title="Phase I corpus"
          lede={
            <>
              <p>
                Phase I assembled and cleaned a {compact(phase1.tokens)}-token Sanskrit corpus ({int(phase1.documents)} documents,{" "}
                {int(phase1.sentences)} sentences). It has no word-split labels, so it enters Phase II as{" "}
                <strong>pretraining</strong>: a character language model learns Sanskrit spelling from it, and its weights
                initialise one of the LSTM splitters.
              </p>
              <p>
                The language model trains on {int(lm.train_lines)} lines ({compact(lm.train_chars)} characters) after
                removing {lm.leaks_removed} lines that overlap the validation or test text, and reaches{" "}
                {lm.best_val_bits_per_char.toFixed(3)} bits per character.
                {gain && (
                  <>
                    {" "}With 50k training pairs, Phase I initialisation adds <strong>+{f3(gain.member_f1_mean)}</strong> member
                    F1 (± {f3(gain.member_f1_std)} over {gain.seeds} paired seeds). With only 5k pairs it did not help (
                    {f3(row("lstm-phase1-5k").member_f1)} vs {f3(row("lstm-random-5k").member_f1)}, one seed).
                  </>
                )}
              </p>
            </>
          }
        >
          <StatGrid>
            <Stat value={compact(phase1.tokens)} label="Tokens" />
            <Stat value={compact(phase1.types)} label="Word types" />
            <Stat value={pct(phase1.character_distribution.devanagari / 100)} label="Devanagari code points" />
            <Stat value={`${phase1.stages.at(-1)?.hapax_type_percentage ?? 0}%`} label="Types seen only once" note="cleaned corpus" />
          </StatGrid>
          <div className="grid gap-5 md:grid-cols-2">
            <Panel title="Rank / frequency, log-log" caption="Top 500 words of the cleaned corpus.">
              <RankFrequencyChart />
            </Panel>
            <Panel
              title="Word types needed for token coverage"
              caption={`Log scale. Half the running text is covered by ${halfCoverage?.type_percentage.toFixed(1)}% of word types; the long tail is why a word list alone cannot split Sanskrit.`}
            >
              <CoverageChart />
            </Panel>
          </div>
          <div className="grid gap-5 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
            <Panel title="Cleaning stages">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Stage</TableHead>
                    <TableHead className="text-right">Tokens</TableHead>
                    <TableHead className="text-right">Types</TableHead>
                    <TableHead className="text-right">TTR</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className="font-mono text-xs tabular-nums">
                  {phase1.stages.map((s) => (
                    <TableRow key={s.name}>
                      <TableCell className="font-sans text-sm">{s.name}</TableCell>
                      <TableCell className="text-right">{int(s.tokens)}</TableCell>
                      <TableCell className="text-right">{int(s.types)}</TableCell>
                      <TableCell className="text-right">{s.type_token_ratio.toFixed(3)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Panel>
            <Panel title="Most frequent words">
              <ul className="flex flex-wrap gap-x-3 gap-y-1">
                {phase1.top_words.slice(0, 30).map((w) => (
                  <li key={w.word} className="deva text-lg" title={`${int(w.frequency)} occurrences`}>
                    {w.word}
                  </li>
                ))}
              </ul>
            </Panel>
          </div>
        </Section>

        <Section id="models" index={4} title="Architectures" lede={<p>Three splitters, all trained on the same 50,000 pairs and evaluated on the same test lines.</p>}>
          <div className="grid gap-x-8 gap-y-10 md:grid-cols-3">
            {MODELS.map((m) => {
              const r = run(m.id);
              return (
                <article key={m.id} className="flex flex-col border-t border-rule pt-3">
                  <p className="text-xs text-muted-foreground">{m.family}</p>
                  <h3 className="mt-1 text-lg font-semibold">{m.name}</h3>
                  <ul className="mt-3 flex-1 space-y-2 text-sm leading-relaxed">
                    {ARCHITECTURE[m.id].map((line) => (
                      <li key={line}>{line}</li>
                    ))}
                  </ul>
                  <dl className="mt-5 grid grid-cols-2 gap-y-2 border-t border-border pt-4 font-mono text-xs tabular-nums">
                    <dt className="text-muted-foreground">Parameters</dt>
                    <dd className="text-right">{compact(r.parameters)}</dd>
                    <dt className="text-muted-foreground">Training</dt>
                    <dd className="text-right">{r.train_minutes} min</dd>
                    <dt className="text-muted-foreground">Best val F1</dt>
                    <dd className="text-right">{f3(r.best_val_member_f1)}</dd>
                    <dt className="text-muted-foreground">Experiment</dt>
                    <dd className="truncate text-right">{r.experiment}</dd>
                  </dl>
                </article>
              );
            })}
          </div>
        </Section>

        <Section
          id="training"
          index={5}
          title="Training"
          lede={<p>Validation member F1 while training; each run keeps its best checkpoint. The LSTMs stop early when validation F1 stops improving.</p>}
        >
          <div className="grid gap-5 md:grid-cols-2">
            <Panel title="LSTMs · validation member F1 by epoch">
              <TrainingChart kind="lstm" />
            </Panel>
            <Panel title="ByT5 · validation member F1 by step">
              <TrainingChart kind="byt5" />
            </Panel>
          </div>
          <Panel title="Phase I character language model · validation bits per character" caption={`Embedding ${lm.settings.emb_dim}, LSTM hidden ${lm.settings.hidden}, ${lm.vocab_size}-symbol vocabulary shared with the splitter.`}>
            <LanguageModelChart />
          </Panel>
        </Section>

        <Section
          id="evaluation"
          index={6}
          title="Evaluation"
          lede={
            <p>
              ByT5 is the most accurate, and the gap widens on long lines: above 100 characters it scores{" "}
              {f3(long("byt5")?.member_f1 ?? 0)} member F1 against {f3(long("lstm-phase1")?.member_f1 ?? 0)} for the best
              LSTM. The LSTMs are about {Math.round(byt5.ms_per_line / phase1Lstm.ms_per_line)}× faster per line.
            </p>
          }
        >
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>System</TableHead>
                  <TableHead className="text-right">Member F1</TableHead>
                  <TableHead className="text-right">Word P</TableHead>
                  <TableHead className="text-right">Word R</TableHead>
                  <TableHead className="text-right">Word F1</TableHead>
                  <TableHead className="text-right">Exact</TableHead>
                  <TableHead className="text-right">CER</TableHead>
                  <TableHead className="text-right">ms / line</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono text-xs tabular-nums">
                {[...evaluation.comparison]
                  .sort((a, b) => b.member_f1 - a.member_f1)
                  .map((r) => (
                    <TableRow key={r.system}>
                      <TableCell className="font-sans text-sm">{SYSTEM_LABELS[r.system] ?? r.system}</TableCell>
                      <TableCell className={cn("text-right font-medium", r.system === "byt5" && "rubric")}>{f3(r.member_f1)}</TableCell>
                      <TableCell className="text-right">{f3(r.word_precision)}</TableCell>
                      <TableCell className="text-right">{f3(r.word_recall)}</TableCell>
                      <TableCell className="text-right">{f3(r.word_f1)}</TableCell>
                      <TableCell className="text-right">{pct(r.exact_match)}</TableCell>
                      <TableCell className="text-right">{pct(r.char_error_rate)}</TableCell>
                      <TableCell className="text-right">{r.ms_per_line ? r.ms_per_line.toFixed(1) : "n/a"}</TableCell>
                    </TableRow>
                  ))}
              </TableBody>
            </Table>
          </div>
          <div className="grid gap-5 md:grid-cols-2">
            <Panel title="Member F1 on the test set">
              <MemberF1Chart />
            </Panel>
            <Panel title="Member F1 by input length" caption="Lines bucketed by source length in characters.">
              <LengthChart />
            </Panel>
          </div>
          <Panel title="Seed check · 50k pairs, three seeds each">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Run</TableHead>
                  <TableHead className="text-right">Mean member F1</TableHead>
                  <TableHead className="text-right">Std</TableHead>
                  <TableHead className="text-right">Min</TableHead>
                  <TableHead className="text-right">Max</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono text-xs tabular-nums">
                {evaluation.seeds.map((s) => (
                  <TableRow key={s.system}>
                    <TableCell className="font-sans text-sm">{SYSTEM_LABELS[s.system] ?? s.system}</TableCell>
                    <TableCell className="text-right">{f3(s.member_f1_mean)}</TableCell>
                    <TableCell className="text-right">{f3(s.member_f1_std)}</TableCell>
                    <TableCell className="text-right">{f3(s.member_f1_min)}</TableCell>
                    <TableCell className="text-right">{f3(s.member_f1_max)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <p className="mt-3 text-xs text-muted-foreground">
              The random-init LSTM above ({f3(randomLstm.member_f1)}) and the Phase I LSTM ({f3(phase1Lstm.member_f1)}) are the
              base-seed runs served in the Reader.
            </p>
          </Panel>
          <Panel title="Which model, for what">
            <dl className="grid gap-x-8 gap-y-4 text-sm leading-relaxed md:grid-cols-3">
              {MODELS.map((m) => (
                <div key={m.id} className="border-t border-border pt-3">
                  <dt className="label text-foreground">{roles[m.id].role}</dt>
                  <dd className="mt-1">
                    <span className="font-medium">{m.short}.</span> <span className="text-muted-foreground">{roles[m.id].basis}</span>
                  </dd>
                </div>
              ))}
            </dl>
            <p className="mt-5 max-w-[75ch] text-sm leading-relaxed">
              ByT5 was not set aside for its accuracy: it is the best model on every test metric. The site starts with the Phase I
              LSTM because it runs on a free plan with one shared vCPU and {HOSTED.cpuHoursPerMonth} hours of CPU a month, where
              ByT5 needs {int(HOSTED.byt5PeakMemoryMb)} MB of memory and {HOSTED.byt5SecondsPerVerse} s per verse against{" "}
              {HOSTED.lstmSecondsPerVerse} s for the LSTM. The default gives up {f3(byt5.member_f1 - phase1Lstm.member_f1)} member F1. ByT5 is
              one click away in the Reader and runs in every comparison; on a local GPU it is the default.
            </p>
          </Panel>
        </Section>

        <Section
          id="errors"
          index={7}
          title="Error analysis"
          lede={
            <>
              <p>
                Every wrong line is put in one class. Most errors are in the <strong>letters</strong>: the model found the
                right places to cut but restored a merged sound wrongly ({int(byt5Errors.letters)} of {int(byt5Errors.errors)} ByT5
                errors). Missed or extra boundaries come next; confusing a compound boundary with a word boundary is rare.
              </p>
              <p>
                Some “errors” are gaps in the gold data rather than the model: DCS occasionally leaves a word of the source
                unanalysed, and every model then appears wrong.
              </p>
            </>
          }
        >
          <Panel title="Wrong test lines by error class">
            <ErrorChart />
          </Panel>
          <div className="grid gap-4 lg:grid-cols-2">
            {errors.examples.map((e) => (
              <ExampleCard key={e.id} example={e} />
            ))}
          </div>
          <p className="text-xs text-muted-foreground">
            Underlined words are not in the gold split. Examples are the first test lines of 25–80 characters in each case.
          </p>
        </Section>

        <Section
          id="lexicon"
          index={8}
          title="Dictionary & retrieval"
          lede={
            <p>
              The Reader&apos;s dictionary maps each split form to candidate lemmas using DCS analyses, then attaches DCS glosses
              and Monier-Williams senses. Candidates are ordered by how often DCS gives each analysis, which is corpus
              evidence, not a judgement about a particular verse.
            </p>
          }
        >
          <StatGrid>
            <Stat value={compact(lexicon.forms)} label="Inflected forms" />
            <Stat value={compact(lexicon.mw_headwords)} label="Monier-Williams headwords" />
            <Stat value={pct(lexiconStats.known_form)} label="Test words with a known form" />
            <Stat value={pct(lexiconStats.with_mw_gloss)} label="Test words with an MW sense" />
          </StatGrid>
          <Panel
            title="Passage retrieval (side experiment)"
            caption={`${int(retrieval.queries)} queries over ${int(retrieval.passages_indexed)} Phase I passages; query = ${retrieval.query}.`}
          >
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Method</TableHead>
                  <TableHead className="text-right">Recall@1</TableHead>
                  <TableHead className="text-right">Recall@10</TableHead>
                  <TableHead className="text-right">MRR</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono text-xs tabular-nums">
                {[
                  ["FastText, IDF-weighted mean", retrieval.fasttext_idf_mean],
                  ["TF-IDF word overlap", retrieval.tfidf_word_overlap],
                ].map(([name, r]) => {
                  const scores = r as Record<string, number>;
                  return (
                    <TableRow key={name as string}>
                      <TableCell className="font-sans text-sm">{name as string}</TableCell>
                      <TableCell className="text-right">{f3(scores["recall@1"])}</TableCell>
                      <TableCell className="text-right">{f3(scores["recall@10"])}</TableCell>
                      <TableCell className="text-right">{f3(scores.mrr)}</TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
            <p className="mt-3 text-xs text-muted-foreground">
              Exact word overlap wins on this task: half of a passage&apos;s own words are a very strong cue. Embeddings are
              kept as a baseline, not used in the Reader.
            </p>
          </Panel>
        </Section>
      </div>

      <footer className="border-t border-rule pt-4 font-mono text-[0.7rem] leading-relaxed text-muted-foreground">
        <p>
          Made from commit {research.git_commit ?? "unknown"} · DCS revision {provenance.dcs_revision} · split seed{" "}
          {provenance.split_seed} · Vedic time slots excluded: {provenance.excluded_time_slots.join(", ")}
        </p>
        <p>
          Licences: DCS {provenance.licences.dcs} · Monier-Williams {provenance.licences.monier_williams}
        </p>
      </footer>
    </div>
  );
}
