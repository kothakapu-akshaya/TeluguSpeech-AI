import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useTranscribe } from "../hooks/useTranscribe";

beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
afterEach(() => vi.unstubAllGlobals());

describe("useTranscribe", () => {
  it("clears data and sets loading on run", async () => {
    (fetch as any).mockResolvedValue(
      new Response(JSON.stringify({ transcript: "హలో", request_id: "r1" }), { status: 200 }),
    );
    const { result } = renderHook(() => useTranscribe());
    expect(result.current.status).toBe("idle");
    await act(async () => {
      await result.current.run(new File(["x"], "a.wav"));
    });
    expect(result.current.status).toBe("success");
    expect(result.current.data?.transcript).toBe("హలో");
  });

  it("prevents overlapping runs", async () => {
    let resolveFetch: (v: Response) => void = () => {};
    (fetch as any).mockImplementation(
      () => new Promise<Response>((res) => { resolveFetch = res; }),
    );
    const { result } = renderHook(() => useTranscribe());
    let p1: Promise<void> | undefined;
    act(() => { p1 = result.current.run(new File(["x"], "a.wav")); });
    expect(result.current.loading).toBe(true);
    // second call while in flight is ignored
    await act(async () => { await result.current.run(new File(["x"], "b.wav")); });
    expect(result.current.loading).toBe(true);
    resolveFetch(new Response(JSON.stringify({ transcript: "ok", request_id: "r" }), { status: 200 }));
    await act(async () => { await p1; });
    expect(result.current.loading).toBe(false);
  });

  it("captures error + requestId on failure", async () => {
    (fetch as any).mockResolvedValue(
      new Response(JSON.stringify({ error_code: "BUSY", message: "busy", request_id: "r9" }), { status: 429 }),
    );
    const { result } = renderHook(() => useTranscribe());
    await act(async () => {
      await result.current.run(new File(["x"], "a.wav"));
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error?.message).toBe("busy");
    expect(result.current.requestId).toBe("r9");
  });
});
