import {
  isApiErrorEnvelope,
  isFormatsResponse,
  isHealthResponse,
  isLanguagesResponse,
  isTranslateSuccess,
  isTranscribeSuccess,
  type ApiErrorEnvelope,
  type FormatsResponse,
  type HealthResponse,
  type LanguagesResponse,
  type TranscribeResult,
  type TranslateResult,
  type TranscribeSuccess,
} from "./types";

const FRIENDLY: Record<string, string> = {
  UNSUPPORTED_FORMAT: "Unsupported or undecodable audio format.",
  TOO_LARGE: "File exceeds the 15 MB limit.",
  TOO_LONG: "Audio exceeds the 5-minute duration limit.",
  DECODE_FAILED: "Could not decode the audio file.",
  BUSY: "Server is busy; try again in a moment.",
  INFERENCE_TIMEOUT: "Transcription timed out.",
  INFERENCE_FAILED: "Transcription failed.",
  MODEL_UNAVAILABLE: "Model is not loaded.",
  NETWORK_ERROR: "Request failed: network error.",
  MALFORMED_RESPONSE: "Unexpected response from server.",
  INVALID_TRANSLATION_INPUT: "The text could not be translated. Check the input and try again.",
  UNSUPPORTED_LANGUAGE: "That language pair is not supported.",
  TRANSLATION_UNAVAILABLE: "Translation is currently unavailable.",
  TRANSLATION_BUSY: "Translation is busy. Please try again shortly.",
  TRANSLATION_TIMEOUT: "Translation took too long. Please try again.",
  TRANSLATION_FAILED: "Translation could not be completed.",
};

export function friendlyMessage(code: string): string {
  return FRIENDLY[code] ?? "Transcription failed.";
}

export async function fetchFormats(signal?: AbortSignal): Promise<FormatsResponse> {
  const res = await fetch("/api/formats", { signal });
  if (!res.ok) throw new Error(`formats request failed (${res.status})`);
  const body: unknown = await res.json();
  if (!isFormatsResponse(body)) throw new Error("malformed formats response");
  return body;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch("/health", { signal });
  if (!res.ok) throw new Error(`health request failed (${res.status})`);
  const body: unknown = await res.json();
  if (!isHealthResponse(body)) throw new Error("malformed health response");
  return body;
}

export async function fetchLanguages(signal?: AbortSignal): Promise<LanguagesResponse> {
  const res = await fetch("/api/languages", { signal });
  if (!res.ok) throw new Error(`languages request failed (${res.status})`);
  const body: unknown = await res.json();
  if (!isLanguagesResponse(body)) throw new Error("malformed languages response");
  return body;
}

export async function translateText(
  text: string,
  sourceLanguage: string,
  targetLanguage: string,
  signal?: AbortSignal,
): Promise<TranslateResult> {
  let res: Response;
  try {
    res = await fetch("/api/translate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text, source_language: sourceLanguage, target_language: targetLanguage }),
      signal,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, code: "NETWORK_ERROR", message: message || friendlyMessage("NETWORK_ERROR") };
  }

  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (res.ok) {
    if (isTranslateSuccess(body)) return { ok: true, data: body };
    return { ok: false, code: "MALFORMED_RESPONSE", message: friendlyMessage("MALFORMED_RESPONSE") };
  }
  const env = isApiErrorEnvelope(body) ? (body as ApiErrorEnvelope) : null;
  const code = env?.error_code ?? `HTTP_${res.status}`;
  const raw = env?.message?.trim();
  return {
    ok: false,
    code,
    message: raw && raw.length > 0 ? raw : friendlyMessage(code),
    requestId: env?.request_id,
  };
}

export async function transcribe(file: File, signal?: AbortSignal): Promise<TranscribeResult> {
  const form = new FormData();
  form.append("audio", file);

  let res: Response;
  try {
    res = await fetch("/transcribe", { method: "POST", body: form, signal });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, code: "NETWORK_ERROR", message: message || friendlyMessage("NETWORK_ERROR") };
  }

  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }

  if (res.ok) {
    if (isTranscribeSuccess(body)) return { ok: true, data: body as TranscribeSuccess };
    return { ok: false, code: "MALFORMED_RESPONSE", message: friendlyMessage("MALFORMED_RESPONSE") };
  }

  const env = isApiErrorEnvelope(body) ? (body as ApiErrorEnvelope) : null;
  const code = env?.error_code ?? `HTTP_${res.status}`;
  const raw = env?.message?.trim();
  const message = raw && raw.length > 0 ? raw : friendlyMessage(code);
  return { ok: false, code, message, requestId: env?.request_id };
}
