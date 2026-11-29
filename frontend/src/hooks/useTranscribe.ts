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
  const [cancellationRequested, setCancellationRequested] = useState(false);
  const inFlightRef = useRef(false);
  const controllerRef = useRef<AbortController | null>(null);
  const sequenceRef = useRef(0);

  const run = useCallback(async (file: File) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    const sequence = ++sequenceRef.current;

    setStatus("loading");
    setData(null);
    setError(null);
    setRequestId(null);
    setCancellationRequested(false);

    try {
      const result: TranscribeResult = await transcribe(file, controller.signal);
      if (sequence !== sequenceRef.current || controller.signal.aborted) return;

      if (result.ok) {
        setData(result.data);
        setRequestId(result.data.request_id);
        setStatus("success");
      } else {
        setError({ code: result.code, message: result.message, requestId: result.requestId });
        setRequestId(result.requestId ?? null);
        setStatus("error");
      }
    } catch (reason) {
      if (sequence !== sequenceRef.current || controller.signal.aborted) return;
      const message = reason instanceof Error ? reason.message : String(reason);
      setError({ code: "NETWORK_ERROR", message });
      setStatus("error");
    } finally {
      if (sequence === sequenceRef.current) {
        inFlightRef.current = false;
        if (controllerRef.current === controller) controllerRef.current = null;
      }
    }
  }, []);

  const clear = useCallback((cancelled: boolean) => {
    sequenceRef.current += 1;
    controllerRef.current?.abort();
    controllerRef.current = null;
    inFlightRef.current = false;
    setStatus("idle");
    setData(null);
    setError(null);
    setRequestId(null);
    setCancellationRequested(cancelled);
  }, []);

  const cancel = useCallback(() => clear(true), [clear]);
  const reset = useCallback(() => clear(false), [clear]);

  useEffect(() => {
    return () => {
      sequenceRef.current += 1;
      controllerRef.current?.abort();
    };
  }, []);

  return {
    status,
    data,
    error,
    requestId,
    run,
    cancel,
    reset,
    cancellationRequested,
    loading: status === "loading",
  };
}
