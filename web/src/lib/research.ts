// Typed view of src/data/research.json, written by `python -m src.padaccheda.export_web`.
// The assignment below makes TypeScript check the file against these types,
// so a change in the export shows up as a build error, not a blank chart.
import type { ModelId } from "@/lib/api";
import raw from "@/data/research.json";

type Settings = Partial<Record<"train_size" | "emb_dim" | "hidden" | "batch_size" | "grad_accum" | "lr" | "epochs" | "warmup_steps" | "patience" | "seed", number>> & {
  init_lm?: string | null;
};

export type HistoryPoint = {
  step?: number;
  epoch: number;
  train_loss: number;
  val_loss?: number;
  val_member_f1: number;
  val_exact: number;
};

export type ModelRun = {
  id: string;
  experiment: string;
  parameters: number;
  train_pairs: number;
  train_minutes: number;
  best_val_member_f1: number;
  transferred: string[];
  settings: Settings;
  history: HistoryPoint[];
};

export type ComparisonRow = {
  system: string;
  lines: number;
  exact_match: number;
  char_error_rate: number;
  word_precision: number;
  word_recall: number;
  word_f1: number;
  member_f1: number;
  changed_member_f1: number;
  ms_per_line: number;
};

export type LengthRow = { system: string; length: string; lines: number; member_f1: number; exact_match: number };
export type SeedRow = {
  system: string;
  seeds: number;
  member_f1_mean: number;
  member_f1_std: number;
  member_f1_min: number;
  member_f1_max: number;
};

export type SplitStats = {
  sentences: number;
  works: number;
  words: number;
  words_and_compound_members: number;
  identity_lines: number;
  mean_source_chars: number;
};

export type ErrorClasses = { lines: number; errors: number; hyphen_vs_space: number; boundary: number; letters: number };
export type Example = {
  id: string;
  work: string;
  source: string;
  target: string;
  predictions: Record<string, string>;
  case: string;
};

export type Research = {
  git_commit: string | null;
  provenance: {
    dcs_revision: string;
    split_seed: number;
    excluded_time_slots: string[];
    licences: Record<string, string>;
  };
  dataset: {
    filtering: Record<string, number>;
    duplicates_removed: Record<string, number>;
    splits: Record<"train" | "val" | "test", SplitStats>;
    phase1_exact_overlap: Record<string, number>;
  };
  phase1: {
    documents: number;
    tokens: number;
    types: number;
    sentences: number;
    character_distribution: Record<string, number>;
    stages: { name: string; tokens: number; types: number; type_token_ratio: number; hapax_type_percentage: number }[];
    coverage: { coverage: number; types: number; type_percentage: number }[];
    top_words: { word: string; frequency: number }[];
    rank_frequency: number[][];
    cleaning: Record<string, number>;
  };
  language_model: {
    train_lines: number;
    train_chars: number;
    vocab_size: number;
    leaks_removed: number;
    best_val_bits_per_char: number;
    settings: Record<string, number>;
    history: { epoch: number; train_loss: number; val_bits_per_char: number }[];
  };
  models: ModelRun[];
  evaluation: { comparison: ComparisonRow[]; by_length: LengthRow[]; seeds: SeedRow[] };
  errors: { error_classes: Record<string, ErrorClasses>; examples: Example[] };
  lexicon: {
    form_lemma_pairs: number;
    forms: number;
    dcs_lemmas: number;
    mw_headwords: number;
    mw_senses: number;
    test_coverage: { words: number; known_form: number; any_candidate: number; with_gloss: number; with_mw_gloss: number };
  };
  retrieval: {
    passages_indexed: number;
    queries: number;
    query: string;
    fasttext_idf_mean: Record<string, number>;
    tfidf_word_overlap: Record<string, number>;
  };
};

export const research: Research = raw;

export const SYSTEM_LABELS: Record<string, string> = {
  byt5: "ByT5-small",
  "lstm-phase1": "LSTM · Phase I init",
  "lstm-random": "LSTM · random init",
  "lstm-phase1-5k": "LSTM · Phase I · 5k pairs",
  "lstm-random-5k": "LSTM · random · 5k pairs",
  identity: "Identity (no split)",
  "phase1-gain": "Phase I − random (paired)",
};

export const LENGTH_ORDER = ["0-25", "26-50", "51-100", ">100"] as const;

export function row(system: string): ComparisonRow {
  const found = research.evaluation.comparison.find((r) => r.system === system);
  if (!found) throw new Error(`research.json has no comparison row for ${system}`);
  return found;
}

export function run(id: string): ModelRun {
  const found = research.models.find((m) => m.id === id);
  if (!found) throw new Error(`research.json has no model ${id}`);
  return found;
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
export const f3 = (x: number) => x.toFixed(3);
export const int = (x: number) => x.toLocaleString("en-US");
export const compact = (x: number) =>
  new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(x);

// Measured on the deployed Vercel functions (1 vCPU, 2 GB), Gita verses of
// 81-88 characters; see docs/PADACCHEDA.md, section 7.2. Not in research.json
// because they come from the hosting, not from the evaluation.
export const HOSTED = {
  byt5SecondsPerVerse: "7.5–8.4",
  lstmSecondsPerVerse: "0.03–0.14",
  byt5PeakMemoryMb: 1251,
  cpuHoursPerMonth: 4,
} as const;

export type ModelRole = { role: string; basis: string };

/**
 * What each model is for, from the test results and the hosting costs.
 * The Reader and the Research Lab both show these, so they cannot disagree.
 */
export function modelRoles(): Record<ModelId, ModelRole> {
  const byt5 = row("byt5");
  const phase1 = row("lstm-phase1");
  const random = row("lstm-random");
  const mean = (system: string) => research.evaluation.seeds.find((s) => s.system === system)?.member_f1_mean ?? 0;
  return {
    byt5: {
      role: "Best predictive performance",
      basis:
        `Highest held-out member F1 (${f3(byt5.member_f1)}) and lowest character error rate (${pct(byt5.char_error_rate)}). ` +
        `On the hosted CPU a verse takes ${HOSTED.byt5SecondsPerVerse} s, so the site starts with the Phase I LSTM; with a local GPU ByT5 is the default.`,
    },
    "lstm-phase1": {
      role: "Recommended online · best lightweight",
      basis:
        `Member F1 ${f3(phase1.member_f1)}, the best LSTM (three-seed mean ${f3(mean("lstm-phase1"))} against ${f3(mean("lstm-random"))} from scratch), ` +
        `at ${HOSTED.lstmSecondsPerVerse} s per verse online. ByT5 splits better; this one is far cheaper to run.`,
    },
    "lstm-random": {
      role: "Control",
      basis: `The same LSTM without Phase I pretraining (member F1 ${f3(random.member_f1)}): it shows what the Phase I corpus adds.`,
    },
  };
}
