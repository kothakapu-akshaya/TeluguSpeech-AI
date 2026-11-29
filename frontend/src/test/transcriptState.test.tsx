import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderHook, act } from "@testing-library/react";
import App from "../App";
import { useLanguagePreferences } from "../hooks/useLanguagePreferences";

function formatsResponse() {
  return new Response(
    JSON.stringify({ soundfile: ["wav", "mp3", "ogg", "flac"], ffmpeg_available: false }),
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

function transcribeResponse(transcript: string, normalized?: string, requestId = "r1") {
  const body: Record<string, unknown> = {
    transcript,
    request_id: requestId,
    audio_duration_s: 1.0,
    processing_time_s: 0.1,
    inference_s: 0.1,
    real_time_factor: 0.1,
    truncated: false,
    generated_tokens: 2,
    original_sample_rate: 16000,
    original_channels: 1,
    resampled: false,
    filename: "a.wav",
  };
  if (normalized !== undefined) body.normalized_transcript = normalized;
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

function mockApi(transcript: string, normalized?: string) {
  vi.stubGlobal("fetch", vi.fn((url: string) => {
    if (url === "/api/formats") return Promise.resolve(formatsResponse());
    return Promise.resolve(transcribeResponse(transcript, normalized));
  }));
}

async function runTranscription(user: ReturnType<typeof userEvent.setup>) {
  await user.upload(screen.getByLabelText("Audio file"), new File(["audio"], "a.wav", { type: "audio/wav" }));
  await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
  await waitFor(() => expect(screen.getByText("Transcription complete.")).toBeInTheDocument());
}

function editor() {
  // Query by stable id: the accessible label changes with the interface language.
  return document.getElementById("transcript") as HTMLTextAreaElement;
}

beforeEach(() => {
  window.localStorage.clear();
  document.documentElement.dataset.theme = "dark";
  document.documentElement.lang = "en";
  mockApi("హలో వాక్యం", "హలో వాక్యం");
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("normalization feedback", () => {
  it("reports that no formatting changes were needed", async () => {
    const user = userEvent.setup();
    render(<App />);
    await runTranscription(user);
    expect(screen.getByText("No formatting changes were needed.")).toBeInTheDocument();
    expect(screen.queryByText("Formatting normalization applied (whitespace collapsed only)."))
      .not.toBeInTheDocument();
  });

  it("reports that formatting normalization was applied", async () => {
    mockApi("  హలో   వాక్యం  ", "హలో వాక్యం");
    const user = userEvent.setup();
    render(<App />);
    await runTranscription(user);
    expect(screen.getByText("Formatting normalization applied (whitespace collapsed only)."))
      .toBeInTheDocument();
  });
});

describe("transcript state management", () => {
  it("preserves original text, normalized text and per-view edits across view switches", async () => {
    mockApi("  హలో   వాక్యం  ", "హలో వాక్యం");
    const user = userEvent.setup();
    render(<App />);
    await runTranscription(user);

    await user.clear(editor());
    await user.type(editor(), "సవరించిన వాక్యం");
    await user.click(screen.getByRole("button", { name: "Show original transcript" }));
    expect(editor().value).toBe("  హలో   వాక్యం  ");

    await user.clear(editor());
    await user.type(editor(), "original edit");
    await user.click(screen.getByRole("button", { name: "Show normalized transcript" }));
    expect(editor().value).toBe("సవరించిన వాక్యం");

    await user.click(screen.getByRole("button", { name: "Show original transcript" }));
    expect(editor().value).toBe("original edit");
    await user.click(screen.getByRole("button", { name: "Reset edits" }));
    expect(editor().value).toBe("  హలో   వాక్యం  ");
    await user.click(screen.getByRole("button", { name: "Show normalized transcript" }));
    expect(editor().value).toBe("హలో వాక్యం");
  });

  it("shows the reset action only when edits exist and copies the selected view", async () => {
    mockApi("  హలో   వాక్యం  ", "హలో వాక్యం");
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    render(<App />);
    await runTranscription(user);
    expect(screen.queryByRole("button", { name: "Reset edits" })).not.toBeInTheDocument();

    await user.clear(editor());
    await user.type(editor(), "సవరణ");
    expect(screen.getByRole("button", { name: "Reset edits" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Copy transcript" }));
    expect(writeText).toHaveBeenCalledWith("సవరణ");
    await user.click(screen.getByRole("button", { name: "Show original transcript" }));
    await user.click(screen.getByRole("button", { name: "Copy transcript" }));
    expect(writeText).toHaveBeenLastCalledWith("  హలో   వాక్యం  ");
  });

  it("clears stale transcript text when a later transcription fails", async () => {
    const user = userEvent.setup();
    render(<App />);
    await runTranscription(user);
    expect(editor().value).toBe("హలో వాక్యం");

    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      return Promise.resolve(new Response(JSON.stringify({ error_code: "BUSY" }), { status: 429 }));
    });
    await user.upload(screen.getByLabelText("Audio file"), new File(["audio"], "b.wav", { type: "audio/wav" }));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());
    expect(editor().value).toBe("");
  });
});

describe("independent preferences and RTL foundation", () => {
  it("keeps interface, typing and translation preferences independent", async () => {
    const user = userEvent.setup();
    render(<App />);
    const interfaceSelect = screen.getByRole("combobox", { name: "Interface language" });
    const typingSelect = screen.getByRole("combobox", { name: "Typing language" });
    expect((typingSelect as HTMLSelectElement).value).toBe("te");

    await user.selectOptions(interfaceSelect, "hi");
    expect((typingSelect as HTMLSelectElement).value).toBe("te");

    await user.selectOptions(typingSelect, "ur");
    expect((interfaceSelect as HTMLSelectElement).value).toBe("hi");
    expect(editor().getAttribute("dir")).toBe("rtl");
    expect(editor().getAttribute("lang")).toBe("ur-IN");
  });

  it("preserves transcript content when the interface language changes", async () => {
    const user = userEvent.setup();
    render(<App />);
    await runTranscription(user);
    await user.clear(editor());
    await user.type(editor(), "నమస్తే Hello, 123!");
    const before = editor().value;
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "te");
    expect(editor().value).toBe(before);
    expect(document.documentElement.lang).toBe("te-IN");
  });

  it("supports Unicode-safe mixed-language editing", async () => {
    const user = userEvent.setup();
    render(<App />);
    await runTranscription(user);
    await user.clear(editor());
    await user.type(editor(), "నమస్తే Hello, 123!");
    expect(editor().value).toBe("నమస్తే Hello, 123!");
    expect(editor().value).not.toContain("\ufffd");
  });

  it("preserves mixed-script text when editing and copying an RTL transcript", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    render(<App />);
    await runTranscription(user);
    await user.selectOptions(screen.getByRole("combobox", { name: "Typing language" }), "ur");
    const textarea = editor();
    expect(textarea.getAttribute("dir")).toBe("rtl");
    expect(textarea.getAttribute("lang")).toBe("ur-IN");

    await user.clear(textarea);
    const mixedText = "اردو text 123 తెలుగు";
    await user.type(textarea, mixedText);
    expect(textarea.value).toBe(mixedText);
    await user.click(screen.getByRole("button", { name: "Copy transcript" }));
    expect(writeText).toHaveBeenCalledWith(mixedText);
  });

  it("does not expose unavailable phonetic controls", async () => {
    render(<App />);
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(screen.queryByText("Native-script typing only; phonetic suggestions are unavailable."))
      .not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalledWith("/api/transliterate", expect.anything());
  });
});

describe("language preferences hook", () => {
  it("does not change translation target or typing language when interface language changes", () => {
    const { result } = renderHook(() => useLanguagePreferences());
    act(() => result.current.setTranslationTarget("ur"));
    expect(result.current.translationTarget).toBe("ur");
    act(() => result.current.setInterfaceLanguage("hi"));
    expect(result.current.typingLanguage).toBe("te");
    expect(result.current.translationTarget).toBe("ur");
    act(() => result.current.setTypingLanguage("bn"));
    expect(result.current.interfaceLanguage).toBe("hi");
    expect(result.current.translationTarget).toBe("ur");
  });

  it("falls back safely when an excluded language is selected programmatically", () => {
    const { result } = renderHook(() => useLanguagePreferences());
    act(() => result.current.setTypingLanguage("mni-mtei"));
    expect(result.current.typingLanguage).toBe("te");
    act(() => result.current.setTypingLanguage("sat"));
    expect(result.current.typingLanguage).toBe("te");
    act(() => result.current.setTypingLanguage("mni-beng"));
    expect(result.current.typingLanguage).toBe("mni-beng");

    act(() => result.current.setTranslationTarget("mni-mtei"));
    expect(result.current.translationTarget).toBe("hi");
    act(() => result.current.setTranslationTarget("sat"));
    expect(result.current.translationTarget).toBe("hi");
  });
});
