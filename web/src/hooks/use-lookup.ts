"use client";

import { useEffect, useState } from "react";

import { api, ApiError, type LookupResult } from "@/lib/api";

export type LookupState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "done"; result: LookupResult }
  | { status: "error"; message: string };

type Settled = { word: string; result: LookupResult } | { word: string; message: string };

/** Dictionary entries for one word. A new word cancels the previous request;
 *  "loading" is derived (the last settled lookup is for another word). */
export function useLookup(word: string | null): LookupState {
  const [settled, setSettled] = useState<Settled | null>(null);

  useEffect(() => {
    if (!word) return;
    const controller = new AbortController();
    api
      .lookup(word, controller.signal)
      .then((result) => setSettled({ word, result }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setSettled({ word, message: error instanceof ApiError ? error.message : "Lookup failed." });
      });
    return () => controller.abort();
  }, [word]);

  if (!word) return { status: "idle" };
  if (settled?.word !== word) return { status: "loading" };
  return "result" in settled ? { status: "done", result: settled.result } : { status: "error", message: settled.message };
}
