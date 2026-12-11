import type { ModelId } from "@/lib/api";

export type ModelInfo = {
  id: ModelId;
  name: string;
  short: string;
  family: string;
  summary: string;
  color: string;
};

// Ordered by validation member F1, best first; the first is the Reader default.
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

export const DEFAULT_MODEL: ModelId = MODELS[0].id;

export function modelInfo(id: string): ModelInfo | undefined {
  return MODELS.find((m) => m.id === id);
}
