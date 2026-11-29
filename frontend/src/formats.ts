import { fetchFormats } from "./api";
import type { FormatsResponse } from "./types";
import type { FormatState } from "./types";

// Re-export the state type from types for convenience.
export type { FormatState } from "./types";

const SOUNDFILE_EXT: Record<string, string> = {
  wav: ".wav",
  flac: ".flac",
  ogg: ".ogg",
  mp3: ".mp3",
};

const FFMPEG_EXTS = [".m4a", ".aac", ".opus"];
const CONSERVATIVE_ACCEPT = ".wav,.flac,.ogg,.mp3";
const CONSERVATIVE_GUIDANCE =
  "Supported: WAV, FLAC, OGG, MP3 — up to 15 MB. (Format detection failed; " +
  "M4A/AAC/OPUS support is unconfirmed.)";

export function buildFormatState(resp: FormatsResponse): FormatState {
  const exts: string[] = [];
  for (const key of resp.soundfile) {
    const ext = SOUNDFILE_EXT[key.toLowerCase()];
    if (ext && !exts.includes(ext)) exts.push(ext);
  }
  if (exts.length === 0) {
    for (const e of [".wav", ".flac", ".ogg", ".mp3"]) {
      if (!exts.includes(e)) exts.push(e);
    }
  }
  if (resp.ffmpeg_available) {
    for (const ext of FFMPEG_EXTS) {
      if (!exts.includes(ext)) exts.push(ext);
    }
  }
  const accept = exts.join(",");
  const names = exts.map((e) => e.slice(1).toUpperCase()).join(", ");
  const ffmpegNote = resp.ffmpeg_available
    ? ""
    : " M4A/AAC/OPUS require FFmpeg, which is not available.";
  const guidance = `Supported: ${names} — up to 15 MB. Short clips (≤ 20 s) transcribe fastest.${ffmpegNote}`;

  return {
    status: "ok",
    accept,
    guidance,
    ffmpegAvailable: resp.ffmpeg_available,
    formats: resp.soundfile,
    detectionFailed: false,
  };
}

export function fallbackFormatState(): FormatState {
  return {
    status: "error",
    accept: CONSERVATIVE_ACCEPT,
    guidance: CONSERVATIVE_GUIDANCE,
    ffmpegAvailable: false,
    formats: null,
    detectionFailed: true,
  };
}

export async function loadFormats(): Promise<FormatState> {
  try {
    const resp = await fetchFormats();
    return buildFormatState(resp);
  } catch {
    return fallbackFormatState();
  }
}
