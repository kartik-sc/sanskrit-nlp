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

// `failures` is filled in by this client, not the API: a model on a separate
// server (ByT5, see BYT5_URL) can fail while the others succeed.
export type CompareResult = { input: string; results: SplitResult[]; failures?: { model: ModelId; message: string }[] };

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

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
// Optional server for ByT5 alone (deploy/byt5): it is too large to share the
// hosted API's function. Unset, ByT5 is served by API_URL like the LSTMs.
export const BYT5_URL = (process.env.NEXT_PUBLIC_BYT5_API_URL || "").replace(/\/$/, "") || null;
export const MAX_TEXT = 2000;
// ByT5 on a CPU takes seconds per verse, and a cold server loads the model first.
const BYT5_TIMEOUT = 120_000;
const MODEL_IDS: readonly ModelId[] = ["byt5", "lstm-phase1", "lstm-random"];

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
  }
}

/** The API's error text: a string detail, or the first message of a validation error. */
function errorDetail(body: { detail?: unknown } | null, status: number): string {
  if (typeof body?.detail === "string") return body.detail;
  if (Array.isArray(body?.detail) && typeof body.detail[0]?.msg === "string") return body.detail[0].msg;
  return `Request failed (${status}).`;
}

async function request<T>(base: string, path: string, init?: RequestInit, timeoutMs = 60_000): Promise<T> {
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = init?.signal ? AbortSignal.any([init.signal, timeout]) : timeout;
  let response: Response;
  try {
    response = await fetch(`${base}${path}`, { ...init, signal });
  } catch (error) {
    if (init?.signal?.aborted) throw error; // cancelled by the caller
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new ApiError("The server took too long to answer. Try again in a moment.", 504);
    }
    throw new ApiError("The segmentation server is not reachable.", null);
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    throw new ApiError(errorDetail(body, response.status), response.status);
  }
  return (await response.json()) as T;
}

const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
  signal,
});

/**
 * Health of the main API, with ByT5 added when its own server answers.
 * default_model stays the main API's (the Phase I LSTM online): the hosted
 * ByT5 is the most accurate model but takes seconds per verse on a shared
 * CPU quota, so it is offered, not started with.
 */
async function health(signal?: AbortSignal): Promise<Health> {
  const byt5 = BYT5_URL ? request<Health>(BYT5_URL, "/health", { signal }, 10_000).catch(() => null) : null;
  const [main, remote] = await Promise.all([request<Health>(API_URL, "/health", { signal }, 8_000), byt5]);
  if (!remote?.models.includes("byt5")) return main;
  return { ...main, models: MODEL_IDS.filter((m) => m === "byt5" || main.models.includes(m)) };
}

function split(text: string, model: ModelId, signal?: AbortSignal): Promise<SplitResult> {
  return model === "byt5" && BYT5_URL
    ? request<SplitResult>(BYT5_URL, "/split", post({ text, model }, signal), BYT5_TIMEOUT)
    : request<SplitResult>(API_URL, "/split", post({ text, model }, signal));
}

/** Every model on one text; with a separate ByT5 server, both are asked at once. */
async function compare(text: string, signal?: AbortSignal): Promise<CompareResult> {
  const main = request<CompareResult>(API_URL, "/compare", post({ text }, signal));
  if (!BYT5_URL) return main;
  const [local, byt5] = await Promise.allSettled([main, split(text, "byt5", signal)]);
  if (local.status === "rejected") throw local.reason;
  if (byt5.status === "fulfilled") return { ...local.value, results: [byt5.value, ...local.value.results] };
  const message = byt5.reason instanceof ApiError ? byt5.reason.message : "ByT5 failed.";
  return { ...local.value, failures: [{ model: "byt5", message }] };
}

export const api = {
  health,
  split,
  compare,
  lookup: (word: string, signal?: AbortSignal) =>
    request<LookupResult>(API_URL, `/lookup/${encodeURIComponent(word)}`, { signal }),
};

export const isRemoteByt5 = BYT5_URL !== null;
