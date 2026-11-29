import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";

function formatsResponse() {
  return new Response(JSON.stringify({ soundfile: ["wav", "mp3", "ogg", "flac"], ffmpeg_available: false }), {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

function transcribeResponse() {
  return new Response(
    JSON.stringify({
      transcript: "హలో",
      request_id: "r1",
      audio_duration_s: 1.0,
      processing_time_s: 0.1,
      inference_s: 0.1,
      real_time_factor: 0.1,
      truncated: true,
      generated_tokens: 2,
      original_sample_rate: 16000,
      original_channels: 1,
      resampled: false,
      filename: "a.wav",
    }),
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

function chooseFile(input: HTMLElement, file: File) {
  fireEvent.change(input, { target: { files: [file] } });
}

beforeEach(() => {
  window.localStorage.clear();
  document.documentElement.dataset.theme = "dark";
  document.documentElement.lang = "en";
  vi.stubGlobal("fetch", vi.fn((url: string) => {
    if (url === "/api/formats") return Promise.resolve(formatsResponse());
    return Promise.resolve(transcribeResponse());
  }));
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("App localization and preferences", () => {
  it("renders the English interface and dynamically loaded format guidance", async () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: "TeluguSpeech-AI" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Convert Speech into Text" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText(/Supported formats: WAV, MP3, OGG, FLAC/i)).toBeInTheDocument());
  });

  it.each([
    ["te", "ప్రసంగాన్ని వచనంగా మార్చండి", "ఆడియో ఫైల్"],
    ["hi", "वाक् को टेक्स्ट में बदलें", "ऑडियो फ़ाइल"],
  ] as const)("renders the %s interface", async (language, heading, audioLabel) => {
    const user = userEvent.setup();
    render(<App />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), language);
    expect(screen.getByRole("heading", { name: heading })).toBeInTheDocument();
    expect(screen.getByLabelText(audioLabel)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: language === "te" ? "లిప్యంతరీకరణ" : "ट्रांसक्रिप्ट" })).toBeInTheDocument();
  });

  it("keeps the selected audio when switching interface language", async () => {
    const user = userEvent.setup();
    render(<App />);
    const audio = new File(["audio"], "meeting.wav", { type: "audio/wav" });
    await user.upload(screen.getByLabelText("Audio file"), audio);
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "hi");
    expect(screen.getByText("meeting.wav")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "ट्रांसक्राइब करें" }));
    await waitFor(() => expect(screen.getByDisplayValue("హలో")).toBeInTheDocument());
  });

  it("persists interface language after remount", async () => {
    const user = userEvent.setup();
    const view = render(<App />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "te");
    expect(window.localStorage.getItem("teluguspeech-language")).toBe("te");
    view.unmount();
    render(<App />);
    expect(screen.getByRole("heading", { name: "ప్రసంగాన్ని వచనంగా మార్చండి" })).toBeInTheDocument();
    expect(document.documentElement.lang).toBe("te-IN");
    expect(document.documentElement.dir).toBe("ltr");
  });

  it("cycles through system, light and dark themes and persists the selection", async () => {
    const user = userEvent.setup();
    const view = render(<App />);
    expect(document.documentElement.dataset.theme).toBe("system");
    await user.click(screen.getByRole("button", { name: "Switch to light theme" }));
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(window.localStorage.getItem("teluguspeech-theme")).toBe("light");
    view.unmount();
    render(<App />);
    expect(document.documentElement.dataset.theme).toBe("light");
    await user.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    await user.click(screen.getByRole("button", { name: "Use system theme" }));
    expect(document.documentElement.dataset.theme).toBe("system");
  });

  it.each([
    ["en", "That file type is not supported"],
    ["te", "ఈ ఫైల్ రకం మద్దతు లేదు"],
    ["hi", "यह फ़ाइल प्रकार समर्थित नहीं है"],
  ] as const)("shows unsupported-file validation in %s", async (language, expectedMessage) => {
    const user = userEvent.setup();
    render(<App />);
    const selector = screen.getByRole("combobox", { name: "Interface language" });
    if (language !== "en") await user.selectOptions(selector, language);
    await waitFor(() => screen.getByText(/Supported formats:|మద్దతు ఉన్న ఫార్మాట్‌లు:|समर्थित फ़ॉर्मैट:/));
    const input = screen.getByLabelText(language === "en" ? "Audio file" : language === "te" ? "ఆడియో ఫైల్" : "ऑडियो फ़ाइल");
    chooseFile(input, new File(["text"], "notes.txt", { type: "text/plain" }));
    expect(screen.getByRole("alert")).toHaveTextContent(expectedMessage);
    const submitName = language === "en" ? "Transcribe audio" : language === "te" ? "లిప్యంతరీకరించండి" : "ट्रांसक्राइब करें";
    await user.click(screen.getByRole("button", { name: submitName }));
    expect(vi.mocked(fetch).mock.calls.filter((call) => call[0] === "/api/formats")).toHaveLength(1);
  });
});

describe("transcription workflow", () => {
  it("validates a missing selection", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Choose an audio file to continue.");
  });

  it("transcribes, shows metadata, preserves Telugu text while editing, and enables download", async () => {
    const user = userEvent.setup();
    const createObjectURL = vi.fn(() => "blob:transcript");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revokeObjectURL });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    render(<App />);
    const audio = new File(["audio"], "a.wav", { type: "audio/wav" });
    await user.upload(screen.getByLabelText("Audio file"), audio);
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));

    await waitFor(() => expect(screen.getByDisplayValue("హలో")).toBeInTheDocument());
    expect(screen.getByText("Transcription complete.")).toBeInTheDocument();
    expect(screen.getByText(/Audio duration/)).toBeInTheDocument();
    expect(screen.getByText(/Processing time/)).toBeInTheDocument();
    expect(screen.getByText(/Real-time factor \(RTF\)/)).toBeInTheDocument();
    expect(screen.getByText(/The output may be incomplete/)).toBeInTheDocument();

    const transcript = screen.getByLabelText("Editable transcript");
    await user.clear(transcript);
    await user.type(transcript, "సవరించిన తెలుగు");
    expect(transcript).toHaveValue("సవరించిన తెలుగు");
    await user.click(screen.getByRole("button", { name: "Download .txt" }));
    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(click).toHaveBeenCalledOnce();
    expect(revokeObjectURL).toHaveBeenCalledOnce();
  });

  it("localizes known backend error codes instead of displaying backend prose", async () => {
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      return Promise.resolve(
        new Response(JSON.stringify({ error_code: "BUSY", message: "server busy" }), { status: 429 }),
      );
    });
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByLabelText("Audio file"), new File(["audio"], "a.wav", { type: "audio/wav" }));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("The service is busy."));
    expect(screen.queryByText("server busy")).not.toBeInTheDocument();
  });

  it("shows the normalized transcript by default and exposes the original", async () => {
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      return Promise.resolve(
        new Response(
          JSON.stringify({
            transcript: "  హలో   వాక్యం  ",
            normalized_transcript: "హలో వాక్యం",
            request_id: "r2",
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
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      );
    });
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByLabelText("Audio file"), new File(["audio"], "a.wav", { type: "audio/wav" }));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));

    await waitFor(() => expect(screen.getByDisplayValue("హలో వాక్యం")).toBeInTheDocument());
    expect(screen.getByText("Formatting normalization applied (whitespace collapsed only)."))
      .toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Show original transcript" }));
    expect((screen.getByLabelText("Editable transcript") as HTMLTextAreaElement).value).toBe("  హలో   వాక్యం  ");
    await user.click(screen.getByRole("button", { name: "Show normalized transcript" }));
    expect((screen.getByLabelText("Editable transcript") as HTMLTextAreaElement).value).toBe("హలో వాక్యం");
  });

  it("copies the currently displayed transcript", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    // userEvent installs its own clipboard stub during setup; override it after.
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      return Promise.resolve(
        new Response(
          JSON.stringify({
            transcript: "  హలో   వాక్యం  ",
            normalized_transcript: "హలో వాక్యం",
            request_id: "r3",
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
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      );
    });
    render(<App />);
    await user.upload(screen.getByLabelText("Audio file"), new File(["audio"], "a.wav", { type: "audio/wav" }));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    await waitFor(() => expect(screen.getByDisplayValue("హలో వాక్యం")).toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: "Copy transcript" }));
    expect(writeText).toHaveBeenCalledWith("హలో వాక్యం");
    await user.click(screen.getByRole("button", { name: "Show original transcript" }));
    await user.click(screen.getByRole("button", { name: "Copy transcript" }));
    expect(writeText).toHaveBeenLastCalledWith("  హలో   వాక్యం  ");
  });

  it("localizes the TOO_LONG duration-limit error", async () => {
    vi.mocked(fetch).mockImplementation((url: string | URL | Request) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      return Promise.resolve(
        new Response(JSON.stringify({ error_code: "TOO_LONG", message: "raw prose" }), { status: 400 }),
      );
    });
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByLabelText("Audio file"), new File(["audio"], "a.wav", { type: "audio/wav" }));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("longer than the 5-minute limit"));
    expect(screen.queryByText("raw prose")).not.toBeInTheDocument();
  });

  it("cancels a transcription and ignores its late response after a new upload", async () => {
    const pending: Array<{
      resolve: (value: Response) => void;
      signal: AbortSignal | undefined;
    }> = [];
    vi.mocked(fetch).mockImplementation((url: string | URL | Request, init?: RequestInit) => {
      if (url === "/api/formats") return Promise.resolve(formatsResponse());
      if (url === "/api/languages") {
        return Promise.resolve(new Response(JSON.stringify({
          schema_version: 1,
          languages: [],
          scripts: [],
          capability_fields: [],
          pilot_verified_translation_targets: [],
          translation_runtime: {
            available: false,
            available_targets: [],
            loaded_checkpoint: null,
            worker_running: false,
          },
          translation_service: { available: false },
          notes: [],
        }), { status: 200, headers: { "content-type": "application/json" } }));
      }
      if (url !== "/transcribe") return Promise.resolve(new Response("{}", { status: 404 }));
      return new Promise<Response>((resolve) => {
        pending.push({ resolve, signal: init?.signal ?? undefined });
      });
    });
    const user = userEvent.setup();
    render(<App />);

    await user.upload(screen.getByLabelText("Audio file"), new File(["one"], "one.wav"));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    await user.click(screen.getByRole("button", { name: "Cancel transcription" }));
    expect(pending[0].signal?.aborted).toBe(true);
    expect(screen.getByText(
      "Cancellation requested. Active decoding or inference may finish first.",
    )).toBeInTheDocument();

    await user.upload(screen.getByLabelText("Audio file"), new File(["two"], "two.wav"));
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    await waitFor(() => expect(pending).toHaveLength(2));
    expect(screen.queryByText(
      "Cancellation requested. Active decoding or inference may finish first.",
    )).not.toBeInTheDocument();

    pending[0].resolve(transcribeResponse());
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(screen.getByRole("button", { name: "Cancel transcription" })).toBeInTheDocument();
    expect(screen.queryByDisplayValue("హలో")).not.toBeInTheDocument();

    pending[1].resolve(transcribeResponse());
    await waitFor(() => expect(screen.getByDisplayValue("హలో")).toBeInTheDocument());
  });
});
