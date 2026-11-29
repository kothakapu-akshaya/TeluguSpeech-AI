import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fetchFormats, fetchLanguages, transcribe } from "../api";

describe("transcribe", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns success data", async () => {
    (fetch as unknown as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify({ transcript: "హలో", request_id: "r1" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    const r = await transcribe(new File(["x"], "a.wav"));
    expect(r.ok).toBe(true);
    if (r.ok) expect(r.data.transcript).toBe("హలో");
  });

  it("uses backend message on error", async () => {
    (fetch as unknown as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify({ error_code: "BUSY", message: "server busy" }), { status: 429 }),
    );
    const r = await transcribe(new File(["x"], "a.wav"));
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.code).toBe("BUSY");
      expect(r.message).toBe("server busy");
    }
  });

  it("falls back to friendly message when message missing", async () => {
    (fetch as unknown as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify({ error_code: "BUSY" }), { status: 429 }),
    );
    const r = await transcribe(new File(["x"], "a.wav"));
    if (!r.ok) expect(r.message).toBe("Server is busy; try again in a moment.");
  });

  it("maps TOO_LONG to a duration-limit message", async () => {
    (fetch as unknown as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify({ error_code: "TOO_LONG" }), { status: 400 }),
    );
    const r = await transcribe(new File(["x"], "a.wav"));
    if (!r.ok) {
      expect(r.code).toBe("TOO_LONG");
      expect(r.message).toContain("5-minute");
    }
  });

  it("handles network failure", async () => {
    (fetch as unknown as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("boom"));
    const r = await transcribe(new File(["x"], "a.wav"));
    if (!r.ok) {
      expect(r.code).toBe("NETWORK_ERROR");
      expect(r.message).toContain("boom");
    }
  });

  it("handles malformed success", async () => {
    (fetch as unknown as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify({ foo: 1 }), { status: 200 }),
    );
    const r = await transcribe(new File(["x"], "a.wav"));
    if (!r.ok) expect(r.code).toBe("MALFORMED_RESPONSE");
  });

  it("sends FormData field 'audio' without setting Content-Type", async () => {
    const mock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ transcript: "", request_id: "r" }), { status: 200 }),
    );
    vi.stubGlobal("fetch", mock);
    await transcribe(new File(["x"], "a.wav"));
    const init = mock.mock.calls[0][1] as { method: string; body: unknown; headers?: unknown };
    expect(init.method).toBe("POST");
    expect(init.body instanceof FormData).toBe(true);
    expect(init.headers).toBeUndefined();
  });
});

describe("fetchFormats", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("parses a valid response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ soundfile: ["wav", "mp3"], ffmpeg_available: true }), {
          status: 200,
        }),
      ),
    );
    const f = await fetchFormats();
    expect(f.ffmpeg_available).toBe(true);
    expect(f.soundfile).toEqual(["wav", "mp3"]);
  });

  it("throws on malformed response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ x: 1 }), { status: 200 })),
    );
    await expect(fetchFormats()).rejects.toThrow();
  });
});

describe("fetchLanguages", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("parses a valid discovery response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({
        schema_version: 1,
        languages: [{ id: "te", bcp47: "te-IN", capabilities: {} }],
        scripts: [],
        capability_fields: [],
        pilot_verified_translation_targets: [],
        translation_runtime: { available: false, available_targets: [], loaded_checkpoint: null, worker_running: false },
        translation_service: { available: false },
        notes: [],
      }), { status: 200 })),
    );
    const result = await fetchLanguages();
    expect(result.languages[0].id).toBe("te");
    expect(result.translation_service.available).toBe(false);
    expect(fetch).toHaveBeenCalledWith("/api/languages", { signal: undefined });
  });

  it("throws on a malformed discovery response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ languages: [] }), { status: 200 })),
    );
    await expect(fetchLanguages()).rejects.toThrow("malformed languages response");
  });
});
