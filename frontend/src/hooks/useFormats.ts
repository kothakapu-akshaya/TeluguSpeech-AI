import { useEffect, useState } from "react";
import { loadFormats } from "../formats";
import type { FormatState } from "../types";

const LOADING: FormatState = {
  status: "loading",
  accept: "",
  guidance: "Loading supported formats…",
  ffmpegAvailable: false,
  formats: null,
  detectionFailed: false,
};

export function useFormats(): FormatState {
  const [state, setState] = useState<FormatState>(LOADING);
  useEffect(() => {
    let cancelled = false;
    loadFormats().then((s) => {
      if (!cancelled) setState(s);
    });
    return () => {
      cancelled = true;
    };
  }, []);
  return state;
}
