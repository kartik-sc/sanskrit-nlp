"use client";

import { ArrowRightIcon, LoaderCircleIcon, RotateCwIcon, ServerOffIcon } from "lucide-react";
import { useRef, useState } from "react";

import { CompareView } from "@/components/reader/compare-view";
import { LexicalExplorer } from "@/components/reader/lexical-explorer";
import { SandhiView } from "@/components/reader/sandhi-view";
import { SegmentedText, type Member, type Script } from "@/components/reader/segmented-text";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useHealth } from "@/hooks/use-health";
import { api, ApiError, MAX_TEXT, type CompareResult, type ModelId, type SplitResult } from "@/lib/api";
import { DEFAULT_MODEL, MODELS, modelInfo } from "@/lib/models";
import { cn } from "@/lib/utils";

// Bhagavadgītā verses: the Gītā is not in DCS, so no model saw them in training.
const EXAMPLES = [
  { label: "Gītā 2.47", text: "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन । मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥" },
  { label: "Gītā 1.1", text: "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः । मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥" },
  { label: "Gītā 2.22 · IAST", text: "vāsāṃsi jīrṇāni yathā vihāya navāni gṛhṇāti naro 'parāṇi" },
] as const;

type Mode = "read" | "compare";
type View = "words" | "sandhi";
type Outcome =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "read"; result: SplitResult }
  | { status: "compare"; result: CompareResult };

export function Reader() {
  const { state: health, retry } = useHealth();
  const [text, setText] = useState<string>(EXAMPLES[0].text);
  const [mode, setMode] = useState<Mode>("read");
  const [model, setModel] = useState<ModelId>(DEFAULT_MODEL);
  const [view, setView] = useState<View>("words");
  const [script, setScript] = useState<Script>("deva");
  const [outcome, setOutcome] = useState<Outcome>({ status: "idle" });
  const [selected, setSelected] = useState<Member | null>(null);
  const inflight = useRef<AbortController | null>(null);
  const explorer = useRef<HTMLDivElement>(null);

  // Below the lg breakpoint the explorer sits under the text, so bring it into view.
  function select(member: Member) {
    setSelected(member);
    if (!window.matchMedia("(min-width: 1024px)").matches) {
      explorer.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  const loaded = health.status === "online" ? health.health.models : [];
  const offline = health.status === "offline";
  const activeModel = loaded.length && !loaded.includes(model) ? loaded[0] : model;
  const trimmed = text.trim();
  const canRun = trimmed.length > 0 && trimmed.length <= MAX_TEXT && health.status === "online" && loaded.length > 0;

  async function run(nextMode: Mode = mode) {
    if (!canRun) return;
    inflight.current?.abort();
    const controller = new AbortController();
    inflight.current = controller;
    setOutcome({ status: "loading" });
    setSelected(null);
    try {
      if (nextMode === "read") {
        setOutcome({ status: "read", result: await api.split(trimmed, activeModel, controller.signal) });
      } else {
        setOutcome({ status: "compare", result: await api.compare(trimmed, controller.signal) });
      }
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

  const words = outcome.status === "read" ? outcome.result.words : [];
  const compounds = words.filter((w) => w.text.includes("-")).length;

  return (
    <div className="mx-auto max-w-7xl px-5 pt-10 pb-16 sm:px-8 lg:pt-14">
      <section className="mb-10 max-w-3xl">
        <p className="eyebrow">The Sanskrit reader</p>
        <h1 className="mt-3 font-display text-[2.7rem] leading-[1.05] tracking-tight sm:text-6xl">
          Every sentence, <em className="text-primary">word by word.</em>
        </h1>
        <p className="mt-4 max-w-2xl text-[0.95rem] leading-relaxed text-muted-foreground">
          Paste a line of Sanskrit. A neural model undoes the sandhi that fuses its words, splits compounds into their
          members, and every word opens onto its possible lemmas in the Digital Corpus of Sanskrit and Monier-Williams.
        </p>
      </section>

      {offline && (
        <div
          role="status"
          className="mb-6 flex flex-col gap-3 rounded-xl border border-destructive/30 bg-destructive/5 p-4 text-sm sm:flex-row sm:items-center sm:justify-between"
        >
          <p className="flex items-start gap-3">
            <ServerOffIcon className="mt-0.5 size-4 shrink-0 text-destructive" />
            <span>
              The segmentation server is not reachable, so the Reader cannot split text right now. The Research Lab still
              works. Locally, start it with <code className="font-mono text-xs">uvicorn src.padaccheda.api:app</code>.
            </span>
          </p>
          <Button variant="outline" size="sm" onClick={retry}>
            <RotateCwIcon /> Retry
          </Button>
        </div>
      )}

      <div className="grid gap-8 lg:grid-cols-[minmax(0,1.85fr)_minmax(0,1fr)]">
        <div className="min-w-0 space-y-6">
          <section className="rounded-xl border border-border bg-card/80 p-5 sm:p-6" aria-label="Input">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <Tabs value={mode} onValueChange={(v) => changeMode(v as Mode)}>
                <TabsList>
                  <TabsTrigger value="read">Read</TabsTrigger>
                  <TabsTrigger value="compare">Compare models</TabsTrigger>
                </TabsList>
              </Tabs>
              <HealthNote health={health} />
            </div>

            <label htmlFor="source" className="eyebrow mt-5 block">
              Original text · Devanagari or IAST
            </label>
            <Textarea
              id="source"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void run();
              }}
              rows={3}
              maxLength={MAX_TEXT}
              placeholder="कर्मण्येवाधिकारस्ते … or karmaṇy evādhikāras te …"
              className="deva mt-2 min-h-28 resize-y border-none bg-transparent px-0 text-[1.6rem] leading-relaxed shadow-none focus-visible:ring-0 md:text-[1.6rem]"
            />

            <div className="mt-2 flex flex-wrap gap-2">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.label}
                  type="button"
                  onClick={() => setText(ex.text)}
                  className="rounded-full border border-border px-3 py-1 text-xs text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
                >
                  {ex.label}
                </button>
              ))}
            </div>

            <div className="mt-5 flex flex-col gap-4 border-t border-border pt-4 sm:flex-row sm:items-center sm:justify-between">
              {mode === "read" ? (
                <ToggleGroup
                  type="single"
                  variant="outline"
                  size="sm"
                  value={activeModel}
                  onValueChange={(v) => v && setModel(v as ModelId)}
                  aria-label="Model"
                >
                  {MODELS.map((m) => (
                    <ToggleGroupItem
                      key={m.id}
                      value={m.id}
                      disabled={health.status === "online" && !loaded.includes(m.id)}
                      className="text-xs"
                    >
                      <span className="size-2 rounded-full" style={{ background: m.color }} aria-hidden />
                      {m.short}
                    </ToggleGroupItem>
                  ))}
                </ToggleGroup>
              ) : (
                <p className="text-xs text-muted-foreground">Runs all loaded models on the same text.</p>
              )}
              <div className="flex items-center gap-3 self-end sm:self-auto">
                <span className="font-mono text-[0.7rem] text-muted-foreground tabular-nums">
                  {trimmed.length}/{MAX_TEXT}
                </span>
                <Button onClick={() => void run()} disabled={!canRun || outcome.status === "loading"}>
                  {outcome.status === "loading" ? <LoaderCircleIcon className="animate-spin" /> : <ArrowRightIcon />}
                  {mode === "read" ? "Segment text" : "Compare"}
                </Button>
              </div>
            </div>
          </section>

          <section className="rounded-xl border border-border bg-card/80 p-5 sm:p-6" aria-label="Segmented text" aria-busy={outcome.status === "loading"}>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="eyebrow">{mode === "read" ? "Segmented text" : "Model comparison"}</p>
              <div className="flex flex-wrap gap-2">
                {mode === "read" && (
                  <ToggleGroup type="single" variant="outline" size="sm" value={view} onValueChange={(v) => v && setView(v as View)} aria-label="View">
                    <ToggleGroupItem value="words" className="text-xs">Words</ToggleGroupItem>
                    <ToggleGroupItem value="sandhi" className="text-xs">Sandhi</ToggleGroupItem>
                  </ToggleGroup>
                )}
                <ToggleGroup type="single" variant="outline" size="sm" value={script} onValueChange={(v) => v && setScript(v as Script)} aria-label="Script">
                  <ToggleGroupItem value="deva" className="deva text-sm">देवनागरी</ToggleGroupItem>
                  <ToggleGroupItem value="iast" className="text-xs italic">IAST</ToggleGroupItem>
                </ToggleGroup>
              </div>
            </div>

            <div className="mt-6 min-h-32">
              {outcome.status === "idle" && (
                <p className="py-8 text-sm text-muted-foreground">
                  {mode === "read" ? "Press “Segment text” to split the line above." : "Press “Compare” to run every model on the line above."}
                </p>
              )}
              {outcome.status === "loading" && (
                <div className="flex flex-wrap gap-3 py-2">
                  {[24, 14, 28, 10, 20, 16].map((w, i) => (
                    <Skeleton key={i} className="h-10" style={{ width: `${w * 4}px` }} />
                  ))}
                </div>
              )}
              {outcome.status === "error" && <p className="py-8 text-sm text-destructive">{outcome.message}</p>}
              {outcome.status === "read" &&
                (view === "words" || script === "iast" ? (
                  <SegmentedText words={words} script={script} selected={selected?.text ?? null} onSelect={select} />
                ) : (
                  <SandhiView alignment={outcome.result.alignment} />
                ))}
              {outcome.status === "read" && view === "sandhi" && script === "iast" && (
                <p className="mt-4 text-xs text-muted-foreground">The sandhi view works on Devanagari aksharas; switch the script to see it.</p>
              )}
              {outcome.status === "compare" && (
                <CompareView result={outcome.result} script={script} selected={selected?.text ?? null} onSelect={select} />
              )}
            </div>

            {outcome.status === "read" && (
              <p className={cn("mt-6 border-t border-border pt-4 text-xs text-muted-foreground")}>
                {words.length} word forms{compounds > 0 && ` · ${compounds} ${compounds === 1 ? "compound" : "compounds"}`} ·{" "}
                {modelInfo(outcome.result.model)?.name} · {outcome.result.latency_ms} ms · select any word to explore it
              </p>
            )}
          </section>
        </div>

        <div ref={explorer} className="scroll-mt-4 lg:sticky lg:top-6 lg:self-start">
          <LexicalExplorer member={selected} />
        </div>
      </div>
    </div>
  );
}

function HealthNote({ health }: { health: ReturnType<typeof useHealth>["state"] }) {
  const label =
    health.status === "checking"
      ? "Connecting…"
      : health.status === "offline"
        ? "Server offline"
        : `${health.health.models.length} models ready`;
  const tone = health.status === "online" ? "bg-sage" : health.status === "offline" ? "bg-destructive" : "bg-gold animate-pulse";
  return (
    <p className="flex items-center gap-2 text-xs text-muted-foreground">
      <span className={cn("size-1.5 rounded-full", tone)} aria-hidden />
      {label}
    </p>
  );
}
