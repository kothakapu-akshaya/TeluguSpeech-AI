import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";
import { translate } from "../i18n";

function formatsResponse() {
  return new Response(JSON.stringify({ soundfile: ["wav"], ffmpeg_available: false }), {
    status: 200, headers: { "content-type": "application/json" },
  });
}

function transcribeResponse() {
  return new Response(JSON.stringify({
    transcript: "నమస్తే", normalized_transcript: "నమస్తే", request_id: "r1",
    audio_duration_s: 1, processing_time_s: 0.1, inference_s: 0.1,
    real_time_factor: 0.1, truncated: false, generated_tokens: 2,
    original_sample_rate: 16000, original_channels: 1, resampled: false, filename: "a.wav",
  }), { status: 200, headers: { "content-type": "application/json" } });
}

function translateResponse(translation: string, target = "hi") {
  return new Response(JSON.stringify({
    translation, source_language: "te", target_language: target, request_id: "tr1",
    model_id: "m", inference_s: 1.2, segment_count: 1,
  }), { status: 200, headers: { "content-type": "application/json" } });
}

function languagesResponse(available: boolean, targets: string[]) {
  return new Response(JSON.stringify({
    schema_version: 1,
    languages: [{ id: "te", bcp47: "te-IN", capabilities: {} }],
    scripts: [], capability_fields: [], pilot_verified_translation_targets: [],
    translation_runtime: { available, available_targets: targets, loaded_checkpoint: null, worker_running: false },
    translation_service: { available }, notes: [],
  }), { status: 200, headers: { "content-type": "application/json" } });
}

function mockFetch(translateImpl?: (url: string, init?: RequestInit) => Promise<Response>) {
  vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => {
    if (url === "/api/formats") return Promise.resolve(formatsResponse());
    if (url === "/api/languages") return Promise.resolve(languagesResponse(true, [
      "bn", "en", "hi", "kn", "ml", "mr", "ta", "ur", "as", "brx", "doi", "gu",
      "ks-arab", "kok", "mai", "mni-mtei", "ne", "or", "pa", "sa", "sat", "sd-arab", "sd-deva",
    ]));
    if (url === "/api/translate") {
      return translateImpl
        ? translateImpl(url, init)
        : Promise.resolve(translateResponse(
          "नमस्ते",
          (JSON.parse(String(init?.body)) as { target_language?: string }).target_language ?? "hi",
        ));
    }
    return Promise.resolve(transcribeResponse());
  }));
}

function editor() {
  return document.getElementById("transcript") as HTMLTextAreaElement;
}

async function transcribe(user: ReturnType<typeof userEvent.setup>) {
  await user.upload(screen.getByLabelText("Audio file"), new File(["a"], "a.wav", { type: "audio/wav" }));
  await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
  await waitFor(() => expect(screen.getByText("Transcription complete.")).toBeInTheDocument());
}

beforeEach(() => {
  window.localStorage.clear();
  document.documentElement.dataset.theme = "dark";
  document.documentElement.lang = "en";
  mockFetch();
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("explicit translation workflow", () => {
  it("translates only when the Translate button is pressed", async () => {
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    expect(vi.mocked(fetch).mock.calls.filter((c) => c[0] === "/api/translate")).toHaveLength(0);

    await user.selectOptions(screen.getByLabelText("Translate to"), "hi");
    await user.clear(editor());
    await user.type(editor(), "నమస్తే");
    expect(vi.mocked(fetch).mock.calls.filter((c) => c[0] === "/api/translate")).toHaveLength(0);

    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Show translated transcript" })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Show translated transcript" }));
    expect(editor().value).toBe("नमस्ते");
    expect(editor().getAttribute("lang")).toBe("hi-IN");
  });

  it("offers only pilot-verified targets", async () => {
    render(<App />);
    const options = Array.from(
      (screen.getByLabelText("Translate to") as HTMLSelectElement).options,
    ).map((option) => option.value);
    expect(options).toHaveLength(21);
    expect(options).not.toContain("ks-deva");
    expect(options).not.toContain("mni-beng");
    expect(options).not.toContain("mni-mtei");
    expect(options).not.toContain("sat");
    expect(options).not.toContain("te");
  });

  it("cancels an in-flight translation and ignores the late response", async () => {
    let resolve: (value: Response) => void = () => undefined;
    mockFetch(() => new Promise<Response>((done) => { resolve = done; }));
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    expect(screen.getByRole("button", { name: "Cancel translation" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel translation" }));
    resolve(translateResponse("late"));
    await new Promise((done) => setTimeout(done, 20));
    expect(screen.queryByText("Show translated transcript")).not.toBeInTheDocument();
  });

  it("shows an API error and supports retry", async () => {
    let attempt = 0;
    mockFetch(() => {
      attempt += 1;
      return attempt === 1
        ? Promise.resolve(new Response(JSON.stringify({ error_code: "TRANSLATION_BUSY" }), { status: 429 }))
        : Promise.resolve(translateResponse("नमस्ते"));
    });
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("busy"));
    await user.click(screen.getByRole("button", { name: "Retry translation" }));
    await waitFor(() => expect(screen.getByText("Show translated transcript")).toBeInTheDocument());
    expect(attempt).toBe(2);
  });

  it("ignores a stale response from an earlier request", async () => {
    mockFetch(() => new Promise<Response>((done) => {
      setTimeout(() => done(translateResponse("old")), 200);
    }));
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await new Promise((done) => setTimeout(done, 20));
    // Cancel the first request and replace it with a fast second one. The late
    // first response must not overwrite the newer request's result.
    await user.click(screen.getByRole("button", { name: "Cancel translation" }));
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      if (url === "/api/translate") return Promise.resolve(translateResponse("new", "ta"));
      return Promise.resolve(transcribeResponse());
    });
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByText("Show translated transcript")).toBeInTheDocument());
    await new Promise((done) => setTimeout(done, 250));
    expect(screen.queryByText("old")).not.toBeInTheDocument();
  });

  it("marks a translation stale after source editing and preserves base transcripts", async () => {
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByText("Show translated transcript")).toBeInTheDocument());
    await user.clear(editor());
    await user.type(editor(), "సవరించిన మూలం");
    expect(screen.getByText("The source text or target language changed after translation. Translate again."))
      .toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Show original transcript" }));
    expect(editor().value).toBe("నమస్తే");
    await user.click(screen.getByRole("button", { name: "Show normalized transcript" }));
    // Returning to the normalized view restores its preserved user edit.
    expect(editor().value).toBe("సవరించిన మూలం");
  });

  it("keeps displayed language tied to the result and replaces old translated edits", async () => {
    let attempt = 0;
    mockFetch(() => {
      attempt += 1;
      return Promise.resolve(
        attempt === 1
          ? translateResponse("Hindi result", "hi")
          : translateResponse("Urdu result", "ur"),
      );
    });
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Show translated transcript" }))
      .toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Show translated transcript" }));
    expect(editor()).toHaveValue("Hindi result");
    expect(editor().getAttribute("lang")).toBe("hi-IN");
    expect(editor().getAttribute("dir")).toBe("ltr");

    await user.clear(editor());
    await user.type(editor(), "edited Hindi result");
    await user.selectOptions(screen.getByLabelText("Translate to"), "ur");
    expect(screen.getByText(
      "The source text or target language changed after translation. Translate again.",
    )).toBeInTheDocument();
    expect(editor().getAttribute("lang")).toBe("hi-IN");
    expect(editor().getAttribute("dir")).toBe("ltr");

    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(editor()).toHaveValue("Urdu result"));
    expect(editor().getAttribute("lang")).toBe("ur-IN");
    expect(editor().getAttribute("dir")).toBe("rtl");

    await user.click(screen.getByRole("button", { name: "Show source transcript" }));
    expect(editor()).toHaveValue("నమస్తే");
    await user.click(screen.getByRole("button", { name: "Show translated transcript" }));
    expect(editor()).toHaveValue("Urdu result");
  });

  it("shows localized translation input errors instead of backend prose", async () => {
    mockFetch(() => Promise.resolve(new Response(JSON.stringify({
      error_code: "INVALID_TRANSLATION_INPUT",
      message: "input exceeds the model position limit",
      request_id: "r-error",
    }), { status: 400 })));
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "te");
    await user.click(screen.getByRole("button", { name: translate("te", "translate") }));
    const localizedError = translate("te", "translationInvalidInput");
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(localizedError));
    expect(screen.getByRole("alert")).not.toHaveTextContent("input exceeds the model position limit");
    expect(screen.getByRole("alert")).toHaveTextContent("r-error");
  });

  it("copies and downloads translated text", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    const createObjectURL = vi.fn(() => "blob:translated");
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    render(<App />);
    await transcribe(user);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByText("Show translated transcript")).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Copy translated transcript" }));
    expect(writeText).toHaveBeenCalledWith("नमस्ते");
    await user.click(screen.getByRole("button", { name: "Download translated .txt" }));
    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(click).toHaveBeenCalledOnce();
  });

  it("renders RTL targets using registry direction", async () => {
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.selectOptions(screen.getByLabelText("Translate to"), "ur");
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByText("Show translated transcript")).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Show translated transcript" }));
    expect(editor().getAttribute("dir")).toBe("rtl");
    expect(editor().getAttribute("lang")).toBe("ur-IN");
  });

  it("keeps interface language independent of translation target and content", async () => {
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.selectOptions(screen.getByLabelText("Translate to"), "ta");
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByText("Show translated transcript")).toBeInTheDocument());
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "te");
    expect((screen.getByLabelText("అనువదించే భాష") as HTMLSelectElement).value).toBe("ta");
    expect(screen.getByRole("button", { name: "అనువాదిత లిప్యంతరీకరణను చూపించు" })).toBeInTheDocument();
    expect(screen.getByLabelText("సవరించగల లిప్యంతరీకరణ")).toHaveValue("నమస్తే");
  });
});

describe("expanded selector and runtime availability", () => {
  it("distinguishes script variants in the selector", async () => {
    render(<App />);
    const options = Array.from(
      (screen.getByLabelText("Translate to") as HTMLSelectElement).options,
    ).map((option) => option.textContent ?? "");
    expect(options.some((label) => label.endsWith("(Kashmiri)"))).toBe(true);
    expect(options.some((label) => label.includes("Sindhi · Devanagari"))).toBe(true);
    expect(options.some((label) => label.includes("Kashmiri · Devanagari"))).toBe(false);
  });

  it("keeps Manipuri Bengali typing while hiding excluded language variants", async () => {
    render(<App />);
    const typingOptions = Array.from(
      (screen.getByLabelText("Typing language") as HTMLSelectElement).options,
    );
    const ids = typingOptions.map((option) => option.value);
    expect(ids).toContain("mni-beng");
    expect(ids).not.toContain("mni-mtei");
    expect(ids).not.toContain("sat");
    expect(typingOptions.find((option) => option.value === "mni-beng")?.textContent)
      .toContain("Manipuri · Bengali");
  });

  it.each(["ks-arab", "sd-arab"])("renders %s as RTL", async (target) => {
    const user = userEvent.setup();
    render(<App />);
    await transcribe(user);
    await user.selectOptions(screen.getByLabelText("Translate to"), target);
    await user.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Show translated transcript" })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Show translated transcript" }));
    expect(editor().getAttribute("dir")).toBe("rtl");
    expect(editor().getAttribute("lang")).toBe(target === "ks-arab" ? "ks-Arab-IN" : "sd-Arab-IN");
  });

  it("uses discovery runtime targets rather than static flags alone", async () => {
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      if (url === "/api/languages") return Promise.resolve(languagesResponse(true, ["hi"]));
      if (url === "/api/translate") return Promise.resolve(translateResponse("नमस्ते"));
      return Promise.resolve(transcribeResponse());
    });
    render(<App />);
    await waitFor(() => {
      const options = Array.from((screen.getByLabelText("Translate to") as HTMLSelectElement).options);
      expect(options.map((option) => option.value)).toEqual(["hi"]);
    });
  });

  it("shows an explicit unavailable message when runtime reports no targets", async () => {
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      if (url === "/api/languages") return Promise.resolve(languagesResponse(false, []));
      if (url === "/api/translate") return Promise.resolve(translateResponse("नमस्ते"));
      return Promise.resolve(transcribeResponse());
    });
    render(<App />);
    await waitFor(() => expect(screen.getByText("Translation service is not available yet.")).toBeInTheDocument());
  });
});
