// Typed client for the Vākya API (src/padaccheda/api.py). The types mirror
// its Pydantic schemas; keep the two in step.

export type ModelId = "byt5" | "lstm-phase1" | "lstm-random";
export type SpanKind = "same" | "boundary" | "rewrite";

export type Word = { text: string; iast: string };
export type AlignmentSpan = { source: string; target: string; kind: SpanKind };

export type SplitResult = {
  model: ModelId;
  input: string;
  output: string;
  output_iast: string;
  words: Word[];
  alignment: AlignmentSpan[];
  latency_ms: number;
};

export type CompareResult = { input: string; results: SplitResult[] };

export type LemmaCandidate = {
  lemma: string;
  lemma_iast: string;
  lemma_id: number | null;
  dcs_frequency: number;
  grammar: string;
  dcs_glosses: string[];
  mw_definitions: string[];
};

export type LookupResult = { word: string; iast: string; candidates: LemmaCandidate[] };

export type Health = {
  status: "ok";
  models: ModelId[];
  default_model: ModelId | null;
  lexicon: boolean;
};

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
export const MAX_TEXT = 2000;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = 60_000): Promise<T> {
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = init?.signal ? AbortSignal.any([init.signal, timeout]) : timeout;
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("The segmentation server is not reachable.", null);
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = typeof body?.detail === "string" ? body.detail : `Request failed (${response.status}).`;
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
  signal,
});

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal }, 8_000),
  split: (text: string, model: ModelId, signal?: AbortSignal) =>
    request<SplitResult>("/split", post({ text, model }, signal)),
  compare: (text: string, signal?: AbortSignal) => request<CompareResult>("/compare", post({ text }, signal)),
  lookup: (word: string, signal?: AbortSignal) =>
    request<LookupResult>(`/lookup/${encodeURIComponent(word)}`, { signal }),
};
