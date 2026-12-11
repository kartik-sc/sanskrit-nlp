import type { ModelId } from "@/lib/api";

export type ModelInfo = {
  id: ModelId;
  name: string;
  short: string;
  family: string;
  summary: string;
  color: string;
};

// Ordered by member F1, best first (validation and test agree). The order is
// not the Reader default: see DEFAULT_MODEL.
export const MODELS: readonly ModelInfo[] = [
  {
    id: "byt5",
    name: "ByT5-small, fine-tuned",
    short: "ByT5",
    family: "Byte-level Transformer",
    summary: "Pretrained multilingual byte-level encoder-decoder, fine-tuned on 50k DCS pairs.",
    color: "var(--chart-1)",
  },
  {
    id: "lstm-phase1",
    name: "LSTM, Phase I pretrained",
    short: "LSTM · Phase I",
    family: "Character BiLSTM + attention",
    summary: "Embedding and first encoder layer start from a character LM trained on the Phase I corpus.",
    color: "var(--chart-2)",
  },
  {
    id: "lstm-random",
    name: "LSTM, from scratch",
    short: "LSTM · scratch",
    family: "Character BiLSTM + attention",
    summary: "Same architecture and data, randomly initialised: the control for Phase I transfer.",
    color: "var(--chart-3)",
  },
];

// Shown until /health answers; then the server's default_model decides: the
// most accurate model it has loaded (ByT5 on a local server), or online the
// Phase I LSTM, because the hosted ByT5 is the slow, rate-limited exception.
export const DEFAULT_MODEL: ModelId = "lstm-phase1";

export function modelInfo(id: string): ModelInfo | undefined {
  return MODELS.find((m) => m.id === id);
}
