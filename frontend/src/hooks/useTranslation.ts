// Explicit, cancellable translation requests with stale-response protection.
import { useCallback, useRef, useState } from "react";
import { translateText } from "../api";
import type { TranslateSuccess } from "../types";

export type TranslationStatus = "idle" | "loading" | "success" | "error";

export interface TranslationError {
  code: string;
  message: string;
  requestId?: string;
}

export interface TranslationData extends TranslateSuccess {
  /** The exact source text that was submitted, for staleness detection. */
  sourceText: string;
  /** The transcript view that supplied the source text. */
  sourceView: "normalized" | "original" | "translated";
}

export function useTranslation() {
  const [status, setStatus] = useState<TranslationStatus>("idle");
  const [data, setData] = useState<TranslationData | null>(null);
  const [error, setError] = useState<TranslationError | null>(null);
  const sequence = useRef(0);
  const controller = useRef<AbortController | null>(null);

  const run = useCallback(async (
    text: string,
    source: string,
    target: string,
    sourceView: TranslationData["sourceView"],
  ) => {
    const current = ++sequence.current;
    controller.current?.abort();
    const active = new AbortController();
    controller.current = active;
    setStatus("loading");
    setError(null);

    const result = await translateText(text, source, target, active.signal);
    // Identity checks prevent stale responses from overwriting newer state.
    if (current !== sequence.current || active.signal.aborted) return;
    if (result.ok) {
      setData({ ...result.data, sourceText: text, sourceView });
      setStatus("success");
    } else {
      setError({ code: result.code, message: result.message, requestId: result.requestId });
      setStatus("error");
    }
  }, []);

  const cancel = useCallback(() => {
    sequence.current += 1;
    controller.current?.abort();
    controller.current = null;
    setStatus("idle");
  }, []);

  const clear = useCallback(() => {
    sequence.current += 1;
    controller.current?.abort();
    setData(null);
    setError(null);
    setStatus("idle");
  }, []);

  return { status, data, error, run, cancel, clear, loading: status === "loading" };
}
