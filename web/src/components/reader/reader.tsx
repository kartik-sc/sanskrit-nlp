"use client";

import { useRef, useState } from "react";

import { CompareView } from "@/components/reader/compare-view";
import { Blade, Cut } from "@/components/reader/cut";
import { LexicalExplorer } from "@/components/reader/lexical-explorer";
import { SandhiView } from "@/components/reader/sandhi-view";
import { SegmentedText, type Script } from "@/components/reader/segmented-text";
import { TextSwitch } from "@/components/reader/text-switch";
import { useHealth, type HealthState } from "@/hooks/use-health";
import { annotate, type Member } from "@/lib/annotate";
import { api, ApiError, isRemoteByt5, MAX_TEXT, type CompareResult, type ModelId, type SplitResult } from "@/lib/api";
import { DEFAULT_MODEL, MODELS, modelInfo } from "@/lib/models";
import type { ModelRole } from "@/lib/research";
import { cn } from "@/lib/utils";

// Bhagavadgītā verses: the Gītā is not in DCS, so no model saw them in training.
const EXAMPLES = [
  { label: "Gītā 2.47", text: "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन । मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥" },
  { label: "Gītā 1.1", text: "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः । मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥" },
  { label: "Gītā 2.22, typed in IAST", text: "vāsāṃsi jīrṇāni yathā vihāya navāni gṛhṇāti naro 'parāṇi" },
] as const;

type Mode = "read" | "compare";
type View = "words" | "sandhi";
type Outcome =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "read"; result: SplitResult }
  | { status: "compare"; result: CompareResult };

export function Reader({ roles }: { roles: Record<ModelId, ModelRole> }) {
  const { state: health, retry } = useHealth();
  const [text, setText] = useState<string>(EXAMPLES[0].text);
  const [mode, setMode] = useState<Mode>("read");
  const [model, setModel] = useState<ModelId | null>(null); // null: the server's default
  const [view, setView] = useState<View>("words");
  const [script, setScript] = useState<Script>("deva");
  const [outcome, setOutcome] = useState<Outcome>({ status: "idle" });
  const [selected, setSelected] = useState<Member | null>(null);
  const [runs, setRuns] = useState(0);
  const inflight = useRef<AbortController | null>(null);
  const dictionary = useRef<HTMLDivElement>(null);

  const loaded = health.status === "online" ? health.health.models : [];
  const preferred = model ?? (health.status === "online" ? health.health.default_model : null) ?? DEFAULT_MODEL;
  const activeModel = loaded.length && !loaded.includes(preferred) ? loaded[0] : preferred;
  const waitsOnByt5 = isRemoteByt5 && (mode === "compare" || activeModel === "byt5");
  const trimmed = text.trim();
  const canRun = trimmed.length > 0 && trimmed.length <= MAX_TEXT && loaded.length > 0;
  const loading = outcome.status === "loading";

  // Below the xl breakpoint the dictionary sits under the text, so bring it into view.
  function select(member: Member) {
    setSelected(member);
    if (!window.matchMedia("(min-width: 1280px)").matches) {
      dictionary.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  async function run(nextMode: Mode = mode) {
    if (!canRun) return;
    inflight.current?.abort();
    const controller = new AbortController();
    inflight.current = controller;
    setOutcome({ status: "loading" });
    setSelected(null);
    try {
      const outcome: Outcome =
        nextMode === "read"
          ? { status: "read", result: await api.split(trimmed, activeModel, controller.signal) }
          : { status: "compare", result: await api.compare(trimmed, controller.signal) };
      setOutcome(outcome);
      setRuns((n) => n + 1);
    } catch (error) {
      if (controller.signal.aborted) return;
      setOutcome({ status: "error", message: error instanceof ApiError ? error.message : "Something went wrong." });
      if (error instanceof ApiError && error.status === null) retry();
    }
  }

  function changeMode(next: Mode) {
    setMode(next);
    if (outcome.status === "read" || outcome.status === "compare") void run(next);
  }

  const words = outcome.status === "read" ? annotate(outcome.result) : [];
  const compounds = words.filter((w) => w.members.length > 1).length;

  return (
    <div className="mx-auto grid max-w-[88rem] px-5 sm:px-8 xl:grid-cols-[15rem_minmax(0,1fr)_23rem]">
      {/* Margin: what this is, examples, server state. */}
      <aside className="border-b border-border py-8 xl:border-r xl:border-b-0 xl:pr-8">
        <h1 className="max-w-md text-[2rem] leading-[1.08] font-semibold tracking-[-0.02em] xl:text-[1.85rem]">
          Split a Sanskrit sentence into its words.
        </h1>
        <p className="mt-4 max-w-md text-sm leading-relaxed text-muted-foreground">
          Sandhi fuses neighbouring words and their sounds. A neural model cuts the line apart, restores what was merged,
          and every word opens onto its dictionary entries. What the model restored is marked in{" "}
          <span className="rubric">red</span>.
        </p>

        <p className="label mt-8">Examples</p>
        <ul className="mt-2 space-y-1">
          {EXAMPLES.map((example) => (
            <li key={example.label}>
              <button
                type="button"
                onClick={() => setText(example.text)}
                className={cn(
                  "text-left text-sm underline-offset-4 hover:underline",
                  text === example.text ? "text-foreground underline decoration-rubric" : "text-muted-foreground",
                )}
              >
                {example.label}
              </button>
            </li>
          ))}
        </ul>

        <ServerState health={health} onRetry={retry} />
      </aside>

      {/* The instrument. */}
      <section className="min-w-0 py-8 xl:px-10" aria-label="Reader">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <TextSwitch
            label="Mode"
            value={mode}
            onChange={changeMode}
            options={[
              { value: "read", label: "Read" },
              { value: "compare", label: "Compare models" },
            ]}
          />
          <span className="num text-[0.7rem] text-muted-foreground">
            {trimmed.length} / {MAX_TEXT}
          </span>
        </div>

        <label htmlFor="source" className="label mt-6 block">
          Source, Devanagari or IAST
        </label>
        <div className="relative mt-1 border-b border-rule">
          <textarea
            id="source"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void run();
            }}
            rows={3}
            maxLength={MAX_TEXT}
            spellCheck={false}
            placeholder="कर्मण्येवाधिकारस्ते … or karmaṇy evādhikāras te …"
            className="deva block min-h-32 w-full resize-y bg-transparent py-2 text-[1.75rem] leading-[1.6] outline-none placeholder:text-muted-foreground/50 focus-visible:outline-none"
          />
          {loading && <Blade />}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
          {mode === "read" ? (
            <TextSwitch
              label="Model"
              value={activeModel}
              onChange={setModel}
              options={MODELS.map((m) => ({
                value: m.id,
                label: m.short,
                disabled: health.status === "online" && !loaded.includes(m.id),
                title: health.status === "online" && !loaded.includes(m.id) ? "Not loaded on this server" : m.name,
              }))}
            />
          ) : (
            <p className="text-sm text-muted-foreground">Every loaded model on the same text.</p>
          )}
          <div className="flex items-center gap-4">
            <span className="hidden font-mono text-[0.7rem] text-muted-foreground sm:inline">Ctrl + Enter</span>
            <button
              type="button"
              onClick={() => void run()}
              disabled={!canRun || loading}
              className="h-10 bg-foreground px-6 font-mono text-xs font-medium tracking-[0.14em] text-background uppercase hover:bg-rubric disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-foreground"
            >
              {loading ? "Cutting" : mode === "read" ? "Split" : "Compare"}
            </button>
          </div>
        </div>
        {mode === "read" && (
          <p className="mt-3 max-w-prose text-xs leading-relaxed text-muted-foreground">
            <span className="text-foreground">{roles[activeModel].role}.</span> {roles[activeModel].basis}
          </p>
        )}

        <div className="mt-12 flex flex-wrap items-baseline justify-between gap-3 border-b border-border pb-2">
          <p className="label">{mode === "read" ? "Output" : "Comparison"}</p>
          <div className="flex flex-wrap gap-x-6">
            {mode === "read" && (
              <TextSwitch
                label="View"
                value={view}
                onChange={setView}
                options={[
                  { value: "words", label: "Words" },
                  { value: "sandhi", label: "Sandhi" },
                ]}
              />
            )}
            <TextSwitch
              label="Script"
              value={script}
              onChange={setScript}
              options={[
                { value: "deva", label: <span className="deva">देवनागरी</span> },
                { value: "iast", label: "IAST" },
              ]}
            />
          </div>
        </div>

        <div className="mt-6 min-h-40" aria-busy={loading}>
          {outcome.status === "idle" && (
            <p className="text-sm text-muted-foreground">
              {mode === "read" ? "Split the source to see its words here." : "Compare to run every model on the source."}
            </p>
          )}
          {loading && <p className="label animate-pulse">Cutting the line</p>}
          {loading && waitsOnByt5 && (
            <p className="mt-2 max-w-prose text-sm text-muted-foreground">
              ByT5 runs on a shared CPU and takes a few seconds per verse. After a quiet spell its first request also loads
              the model, which can take up to a minute.
            </p>
          )}
          {outcome.status === "error" && <p className="text-sm text-destructive">{outcome.message}</p>}
          {outcome.status === "read" && (
            <Cut key={runs}>
              {view === "words" || script === "iast" ? (
                <SegmentedText words={words} script={script} selected={selected?.text ?? null} onSelect={select} />
              ) : (
                <SandhiView alignment={outcome.result.alignment} />
              )}
              {view === "sandhi" && script === "iast" && (
                <p className="mt-4 text-xs text-muted-foreground">The sandhi view works on Devanagari aksharas; switch the script to see it.</p>
              )}
            </Cut>
          )}
          {outcome.status === "compare" && (
            <Cut key={runs}>
              <CompareView result={outcome.result} script={script} selected={selected?.text ?? null} onSelect={select} />
            </Cut>
          )}
        </div>

        {outcome.status === "read" && (
          <p className="num mt-8 border-t border-border pt-3 text-[0.7rem] text-muted-foreground">
            {words.length} words
            {compounds > 0 && ` · ${compounds} ${compounds === 1 ? "compound" : "compounds"}`} ·{" "}
            {modelInfo(outcome.result.model)?.short} · {outcome.result.latency_ms} ms
          </p>
        )}
      </section>

      {/* Dictionary rail. */}
      <div ref={dictionary} className="scroll-mt-4 border-t border-border py-8 xl:border-t-0 xl:border-l xl:pl-8">
        <div className="xl:sticky xl:top-8">
          <LexicalExplorer member={selected} />
        </div>
      </div>
    </div>
  );
}

function ServerState({ health, onRetry }: { health: HealthState; onRetry: () => void }) {
  return (
    <div className="mt-10 border-t border-border pt-3 font-mono text-[0.7rem] leading-relaxed text-muted-foreground">
      {health.status === "checking" && <p className="animate-pulse">Connecting to the API</p>}
      {health.status === "online" && (
        <p>
          API online · {health.health.models.length} {health.health.models.length === 1 ? "model" : "models"}
          {!health.health.lexicon && " · no dictionary"}
        </p>
      )}
      {health.status === "offline" && (
        <>
          <p className="rubric">API not reachable.</p>
          <p className="mt-1">
            The Reader needs it; the Research page does not. Locally: <code>uvicorn src.padaccheda.api:app</code>.
          </p>
          <button type="button" onClick={onRetry} className="mt-2 text-foreground underline underline-offset-4 hover:text-rubric">
            Retry
          </button>
        </>
      )}
    </div>
  );
}
