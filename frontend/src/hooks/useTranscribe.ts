import { useCallback, useEffect, useRef, useState } from "react";
import { transcribe } from "../api";
import type { TranscribeResult, TranscribeSuccess } from "../types";

export type TranscribeStatus = "idle" | "loading" | "success" | "error";

export interface TranscribeError {
  code: string;
  message: string;
  requestId?: string;
}

export function useTranscribe() {
  const [status, setStatus] = useState<TranscribeStatus>("idle");
  const [data, setData] = useState<TranscribeSuccess | null>(null);
  const [error, setError] = useState<TranscribeError | null>(null);
  const [requestId, setRequestId] = useState<string | null>(null);
  const inFlightRef = useRef(false);
  const controllerRef = useRef<AbortController | null>(null);

  const run = useCallback(async (file: File) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;

    setStatus("loading");
    setData(null);
    setError(null);
    setRequestId(null);

    const result: TranscribeResult = await transcribe(file, controller.signal);
    if (controller.signal.aborted) {
      inFlightRef.current = false;
      return;
    }

    if (result.ok) {
      setData(result.data);
      setRequestId(result.data.request_id);
      setStatus("success");
    } else {
      setError({ code: result.code, message: result.message, requestId: result.requestId });
      setRequestId(result.requestId ?? null);
      setStatus("error");
    }
    inFlightRef.current = false;
  }, []);

  const reset = useCallback(() => {
    controllerRef.current?.abort();
    inFlightRef.current = false;
    setStatus("idle");
    setData(null);
    setError(null);
    setRequestId(null);
  }, []);

  useEffect(() => {
    return () => {
      controllerRef.current?.abort();
    };
  }, []);

  return { status, data, error, requestId, run, reset, loading: status === "loading" };
}
