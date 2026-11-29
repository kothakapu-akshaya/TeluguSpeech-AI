// Strongly typed contracts mirroring the Starlette backend (src/teluguspeech/web).

import type { LanguageInfo } from "./languages";

export type ErrorCode =
  | "UNSUPPORTED_FORMAT"
  | "TOO_LARGE"
  | "TOO_LONG"
  | "DECODE_FAILED"
  | "BUSY"
  | "INFERENCE_TIMEOUT"
  | "INFERENCE_FAILED"
  | "MODEL_UNAVAILABLE"
  | "INVALID_TRANSLATION_INPUT"
  | "UNSUPPORTED_LANGUAGE"
  | "TRANSLATION_UNAVAILABLE"
  | "TRANSLATION_BUSY"
  | "TRANSLATION_TIMEOUT"
  | "TRANSLATION_FAILED";

export interface FormatsResponse {
  soundfile: string[];
  ffmpeg_available: boolean;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  load_error: string | null;
  ffmpeg_available: boolean;
  soundfile_formats: string[];
  inflight: number;
  rejected_busy: number;
}

export interface TranscribeSuccess {
  /** Original, unmodified ASR hypothesis. */
  transcript: string;
  /** Whitespace-normalized copy (formatting only). Optional for old servers. */
  normalized_transcript?: string;
  audio_duration_s: number;
  processing_time_s: number;
  inference_s: number;
  real_time_factor: number;
  truncated: boolean;
  generated_tokens: number;
  original_sample_rate: number;
  original_channels: number;
  resampled: boolean;
  filename: string;
  request_id: string;
}

export interface ApiErrorEnvelope {
  error_code: ErrorCode | string;
  message?: string;
  request_id?: string;
}

export interface LanguagesResponse {
  schema_version: number;
  languages: LanguageInfo[];
  capability_fields: string[];
  scripts: Array<{ code: string; name: string; directions: string[] }>;
  pilot_verified_translation_targets: string[];
  translation_runtime: {
    available: boolean;
    available_targets: string[];
    loaded_checkpoint: string | null;
    worker_running: boolean;
  };
  translation_service: {
    advertised: boolean;
    implemented: boolean;
    runtime_verified: boolean;
    available: boolean;
    limitations: string;
  };
  notes: string[];
}

export interface TranslateSuccess {
  translation: string;
  source_language: string;
  target_language: string;
  request_id: string;
  model_id: string;
  inference_s: number;
  segment_count: number;
}

export type TranscribeResult =
  | { ok: true; data: TranscribeSuccess }
  | { ok: false; code: string; message: string; requestId?: string };

export type TranslateResult =
  | { ok: true; data: TranslateSuccess }
  | { ok: false; code: string; message: string; requestId?: string };

export function isFormatsResponse(value: unknown): value is FormatsResponse {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  if (!Array.isArray(v.soundfile) || typeof v.ffmpeg_available !== "boolean") return false;
  return v.soundfile.every((x) => typeof x === "string");
}

export function isHealthResponse(value: unknown): value is HealthResponse {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.status === "string" &&
    typeof v.model_loaded === "boolean" &&
    (v.load_error === null || typeof v.load_error === "string") &&
    typeof v.ffmpeg_available === "boolean" &&
    Array.isArray(v.soundfile_formats) &&
    v.soundfile_formats.every((x) => typeof x === "string") &&
    typeof v.inflight === "number" &&
    typeof v.rejected_busy === "number"
  );
}

export function isLanguagesResponse(value: unknown): value is LanguagesResponse {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.schema_version === "number" &&
    Array.isArray(v.languages) &&
    v.languages.length > 0 &&
    v.languages.every(
      (item) =>
        typeof item === "object" &&
        item !== null &&
        typeof (item as Record<string, unknown>).id === "string" &&
        typeof (item as Record<string, unknown>).bcp47 === "string" &&
        typeof (item as Record<string, unknown>).capabilities === "object",
    ) &&
    Array.isArray(v.scripts) &&
    Array.isArray(v.capability_fields) &&
    Array.isArray(v.pilot_verified_translation_targets) &&
    typeof v.translation_runtime === "object" &&
    v.translation_runtime !== null &&
    typeof (v.translation_runtime as Record<string, unknown>).available === "boolean" &&
    Array.isArray((v.translation_runtime as Record<string, unknown>).available_targets) &&
    typeof v.translation_service === "object" &&
    v.translation_service !== null &&
    typeof (v.translation_service as Record<string, unknown>).available === "boolean"
  );
}

export function isTranscribeSuccess(value: unknown): value is TranscribeSuccess {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v.transcript === "string" && typeof v.request_id === "string";
}

export function isTranslateSuccess(value: unknown): value is TranslateSuccess {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.translation === "string" &&
    typeof v.source_language === "string" &&
    typeof v.target_language === "string" &&
    typeof v.request_id === "string" &&
    typeof v.model_id === "string" &&
    typeof v.inference_s === "number" &&
    typeof v.segment_count === "number"
  );
}

export function isApiErrorEnvelope(value: unknown): value is ApiErrorEnvelope {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v.error_code === "string";
}

export interface FormatState {
  status: "loading" | "ok" | "error";
  accept: string;
  guidance: string;
  ffmpegAvailable: boolean;
  formats: string[] | null;
  detectionFailed: boolean;
}
