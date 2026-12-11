"use client";

import { useCallback, useEffect, useState } from "react";

import { api, type Health } from "@/lib/api";

export type HealthState =
  | { status: "checking" }
  | { status: "online"; health: Health }
  | { status: "offline" };

/** Asks the API which models are loaded; the Reader adapts to the answer. */
export function useHealth() {
  const [state, setState] = useState<HealthState>({ status: "checking" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    api
      .health(controller.signal)
      .then((health) => setState({ status: "online", health }))
      .catch(() => {
        if (!controller.signal.aborted) setState({ status: "offline" });
      });
    return () => controller.abort();
  }, [attempt]);

  const retry = useCallback(() => {
    setState({ status: "checking" });
    setAttempt((n) => n + 1);
  }, []);

  return { state, retry };
}
