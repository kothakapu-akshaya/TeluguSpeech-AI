import { describe, expect, it } from "vitest";
import { buildFormatState, fallbackFormatState } from "../formats";

describe("buildFormatState", () => {
  it("includes FFmpeg-only extensions when confirmed", () => {
    const s = buildFormatState({ soundfile: ["wav", "mp3", "ogg", "flac"], ffmpeg_available: true });
    expect(s.accept).toContain(".m4a");
    expect(s.accept).toContain(".aac");
    expect(s.accept).toContain(".opus");
    expect(s.detectionFailed).toBe(false);
    expect(s.status).toBe("ok");
  });

  it("excludes FFmpeg-only extensions when not confirmed", () => {
    const s = buildFormatState({ soundfile: ["wav", "mp3", "ogg", "flac"], ffmpeg_available: false });
    expect(s.accept).not.toContain(".m4a");
    expect(s.accept).not.toContain(".aac");
    expect(s.accept).not.toContain(".opus");
    expect(s.guidance).toContain("FFmpeg, which is not available");
    expect(s.ffmpegAvailable).toBe(false);
  });

  it("falls back to conservative accept list on detection failure", () => {
    const s = fallbackFormatState();
    expect(s.accept).toBe(".wav,.flac,.ogg,.mp3");
    expect(s.detectionFailed).toBe(true);
    expect(s.status).toBe("error");
    expect(s.ffmpegAvailable).toBe(false);
  });
});
