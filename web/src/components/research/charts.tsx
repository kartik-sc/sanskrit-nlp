"use client";

import { Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, XAxis, YAxis } from "recharts";

import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { compact, LENGTH_ORDER, research, SYSTEM_LABELS } from "@/lib/research";

const MODEL_CONFIG = {
  byt5: { label: SYSTEM_LABELS.byt5, color: "var(--chart-1)" },
  "lstm-phase1": { label: SYSTEM_LABELS["lstm-phase1"], color: "var(--chart-2)" },
  "lstm-random": { label: SYSTEM_LABELS["lstm-random"], color: "var(--chart-3)" },
} satisfies ChartConfig;

const MAIN_MODELS = Object.keys(MODEL_CONFIG) as (keyof typeof MODEL_CONFIG)[];
const axis = { tickLine: false, axisLine: false, tickMargin: 8, fontSize: 11 } as const;

/** Test member F1 for every evaluated system, best first. */
export function MemberF1Chart() {
  const colors: Record<string, string> = {
    byt5: "var(--chart-1)",
    "lstm-phase1": "var(--chart-2)",
    "lstm-random": "var(--chart-3)",
  };
  const data = [...research.evaluation.comparison]
    .sort((a, b) => b.member_f1 - a.member_f1)
    .map((r) => ({
      system: SYSTEM_LABELS[r.system] ?? r.system,
      member_f1: r.member_f1,
      fill: colors[r.system] ?? "var(--chart-4)",
    }));
  return (
    <ChartContainer config={{ member_f1: { label: "Member F1" } }} className="h-70 w-full">
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 44 }}>
        <CartesianGrid horizontal={false} strokeDasharray="2 4" />
        <XAxis type="number" domain={[0, 1]} {...axis} />
        <YAxis type="category" dataKey="system" width={168} {...axis} />
        <ChartTooltip cursor={{ fill: "var(--muted)" }} content={<ChartTooltipContent hideIndicator />} />
        <Bar dataKey="member_f1" radius={3} barSize={18}>
          <LabelList dataKey="member_f1" position="right" className="fill-foreground font-mono" fontSize={11} formatter={(v) => Number(v).toFixed(3)} />
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}

/** Member F1 by source length: where the Transformer pulls away. */
export function LengthChart() {
  const data = LENGTH_ORDER.map((length) => {
    const point: Record<string, string | number> = { length };
    for (const r of research.evaluation.by_length) if (r.length === length) point[r.system] = r.member_f1;
    return point;
  });
  return (
    <ChartContainer config={MODEL_CONFIG} className="h-70 w-full">
      <LineChart data={data} margin={{ left: 4, right: 16, top: 8 }}>
        <CartesianGrid vertical={false} strokeDasharray="2 4" />
        <XAxis dataKey="length" {...axis} tickFormatter={(v) => `${v} chars`} />
        <YAxis domain={[0.6, 0.95]} {...axis} width={40} />
        <ChartTooltip content={<ChartTooltipContent />} />
        <ChartLegend content={<ChartLegendContent />} />
        {MAIN_MODELS.map((m) => (
          <Line key={m} dataKey={m} stroke={`var(--color-${m})`} strokeWidth={2} dot={{ r: 3 }} type="linear" />
        ))}
      </LineChart>
    </ChartContainer>
  );
}

/** Validation member F1 during training. LSTMs are logged per epoch, ByT5 every 800 steps. */
export function TrainingChart({ kind }: { kind: "lstm" | "byt5" }) {
  const ids = kind === "lstm" ? (["lstm-phase1", "lstm-random"] as const) : (["byt5"] as const);
  const key = kind === "lstm" ? "epoch" : "step";
  const runs = research.models.filter((m) => (ids as readonly string[]).includes(m.id));
  const xs = [...new Set(runs.flatMap((m) => m.history.map((h) => (key === "step" ? (h.step ?? 0) : h.epoch))))].sort((a, b) => a - b);
  const data = xs.map((x) => {
    const point: Record<string, number> = { x };
    for (const m of runs) {
      const h = m.history.find((p) => (key === "step" ? p.step : p.epoch) === x);
      if (h) point[m.id] = h.val_member_f1;
    }
    return point;
  });
  return (
    <ChartContainer config={MODEL_CONFIG} className="h-60 w-full">
      <LineChart data={data} margin={{ left: 4, right: 16, top: 8 }}>
        <CartesianGrid vertical={false} strokeDasharray="2 4" />
        <XAxis dataKey="x" {...axis} tickFormatter={(v) => (key === "step" ? compact(v) : String(v))} />
        <YAxis domain={["dataMin - 0.02", "dataMax + 0.01"]} {...axis} width={44} tickFormatter={(v) => Number(v).toFixed(2)} />
        <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `${key} ${p?.[0]?.payload?.x ?? ""}`} />} />
        {ids.length > 1 && <ChartLegend content={<ChartLegendContent />} />}
        {ids.map((m) => (
          <Line key={m} dataKey={m} stroke={`var(--color-${m})`} strokeWidth={2} dot={{ r: 2.5 }} type="linear" />
        ))}
      </LineChart>
    </ChartContainer>
  );
}

/** Character LM: validation bits per character by epoch. */
export function LanguageModelChart() {
  const data = research.language_model.history;
  return (
    <ChartContainer config={{ val_bits_per_char: { label: "Val bits/char", color: "var(--chart-2)" } }} className="h-50 w-full">
      <LineChart data={data} margin={{ left: 4, right: 16, top: 8 }}>
        <CartesianGrid vertical={false} strokeDasharray="2 4" />
        <XAxis dataKey="epoch" {...axis} />
        <YAxis domain={["dataMin - 0.02", "dataMax + 0.02"]} {...axis} width={40} tickFormatter={(v) => Number(v).toFixed(2)} />
        <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `epoch ${p?.[0]?.payload?.epoch ?? ""}`} />} />
        <Line dataKey="val_bits_per_char" stroke="var(--color-val_bits_per_char)" strokeWidth={2} dot={false} type="linear" />
      </LineChart>
    </ChartContainer>
  );
}

/** Zipf-style rank/frequency curve of the cleaned Phase I corpus, log-log. */
export function RankFrequencyChart() {
  const data = research.phase1.rank_frequency.map(([rank, frequency]) => ({ rank, frequency }));
  return (
    <ChartContainer config={{ frequency: { label: "Frequency", color: "var(--chart-1)" } }} className="h-60 w-full">
      <LineChart data={data} margin={{ left: 4, right: 16, top: 8 }}>
        <CartesianGrid strokeDasharray="2 4" />
        <XAxis dataKey="rank" type="number" scale="log" domain={[1, "dataMax"]} {...axis} ticks={[1, 10, 100, 500]} />
        <YAxis dataKey="frequency" type="number" scale="log" domain={["dataMin", "dataMax"]} {...axis} width={48} tickFormatter={compact} />
        <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `rank ${p?.[0]?.payload?.rank ?? ""}`} />} />
        <Line dataKey="frequency" stroke="var(--color-frequency)" strokeWidth={2} dot={false} />
      </LineChart>
    </ChartContainer>
  );
}

/** How many distinct word types cover a given share of running text. */
export function CoverageChart() {
  const data = research.phase1.coverage.map((c) => ({ coverage: `${Math.round(c.coverage * 100)}%`, types: c.types }));
  return (
    <ChartContainer config={{ types: { label: "Word types needed", color: "var(--chart-3)" } }} className="h-60 w-full">
      <BarChart data={data} margin={{ left: 4, right: 16, top: 20 }}>
        <CartesianGrid vertical={false} strokeDasharray="2 4" />
        <XAxis dataKey="coverage" {...axis} />
        <YAxis scale="log" domain={[10, "dataMax"]} {...axis} width={48} tickFormatter={compact} allowDataOverflow />
        <ChartTooltip cursor={{ fill: "var(--muted)" }} content={<ChartTooltipContent />} />
        <Bar dataKey="types" fill="var(--color-types)" radius={[3, 3, 0, 0]}>
          <LabelList dataKey="types" position="top" fontSize={10} className="fill-muted-foreground font-mono" formatter={(v) => compact(Number(v))} />
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}

const ERROR_CONFIG = {
  letters: { label: "Letters (sandhi restored wrongly)", color: "var(--chart-1)" },
  boundary: { label: "Boundary missed or extra", color: "var(--chart-3)" },
  hyphen_vs_space: { label: "Compound vs word boundary", color: "var(--chart-2)" },
} satisfies ChartConfig;

/** Wrong test lines per model, split into the three error classes. */
export function ErrorChart() {
  const data = MAIN_MODELS.map((m) => ({ model: SYSTEM_LABELS[m], ...research.errors.error_classes[m] }));
  return (
    <ChartContainer config={ERROR_CONFIG} className="h-55 w-full">
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
        <CartesianGrid horizontal={false} strokeDasharray="2 4" />
        <XAxis type="number" {...axis} />
        <YAxis type="category" dataKey="model" width={150} {...axis} />
        <ChartTooltip cursor={{ fill: "var(--muted)" }} content={<ChartTooltipContent />} />
        <ChartLegend content={<ChartLegendContent />} />
        {(Object.keys(ERROR_CONFIG) as (keyof typeof ERROR_CONFIG)[]).map((k, i, all) => (
          <Bar key={k} dataKey={k} stackId="e" fill={`var(--color-${k})`} barSize={22} radius={i === all.length - 1 ? [0, 3, 3, 0] : 0} />
        ))}
      </BarChart>
    </ChartContainer>
  );
}
