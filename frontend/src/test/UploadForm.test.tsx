import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { UploadForm } from "../components/UploadForm";
import { translate, type Language } from "../i18n";
import type { FormatState } from "../types";

const okFormats: FormatState = {
  status: "ok",
  accept: ".wav,.mp3,.ogg,.flac,.m4a,.aac,.opus",
  guidance: "Supported: WAV, MP3, OGG, FLAC, M4A, AAC, OPUS — up to 15 MB.",
  ffmpegAvailable: true,
  formats: ["wav", "mp3", "ogg", "flac"],
  detectionFailed: false,
};

const noFfmpegFormats: FormatState = {
  status: "ok",
  accept: ".wav,.mp3,.ogg,.flac",
  guidance: "Supported: WAV, MP3, OGG, FLAC — up to 15 MB. M4A/AAC/OPUS require FFmpeg, which is not available.",
  ffmpegAvailable: false,
  formats: ["wav", "mp3", "ogg", "flac"],
  detectionFailed: false,
};

const fallbackFormats: FormatState = {
  status: "error",
  accept: ".wav,.flac,.ogg,.mp3",
  guidance: "Supported: WAV, FLAC, OGG, MP3 — up to 15 MB. (Format detection failed; M4A/AAC/OPUS support is unconfirmed.)",
  ffmpegAvailable: false,
  formats: null,
  detectionFailed: true,
};

function renderForm(
  formats: FormatState,
  language: Language = "en",
  loading = false,
  onCancel = vi.fn(),
  cancellationRequested = false,
) {
  const onSubmit = vi.fn();
  render(
    <UploadForm
      formats={formats}
      loading={loading}
      onSubmit={onSubmit}
      onCancel={onCancel}
      cancellationRequested={cancellationRequested}
      t={(key) => translate(language, key)}
    />,
  );
  return onSubmit;
}

function selectFile(file: File) {
  fireEvent.change(screen.getByLabelText(/Audio file|ఆడియో ఫైల్|ऑडियो फ़ाइल/i), {
    target: { files: [file] },
  });
}

describe("UploadForm", () => {
  it("shows unsupported-file validation and blocks the submit", async () => {
    const user = userEvent.setup();
    const onSubmit = renderForm(okFormats);
    selectFile(new File(["x"], "clip.txt", { type: "text/plain" }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "That file type is not supported. Choose one of: WAV, MP3, OGG, FLAC, M4A, AAC, OPUS.",
    );
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("does not list FFmpeg-dependent formats when unavailable", () => {
    renderForm(noFfmpegFormats);
    selectFile(new File(["x"], "clip.m4a", { type: "audio/mp4" }));
    expect(screen.getByRole("alert")).toHaveTextContent("WAV, MP3, OGG, FLAC");
    expect(screen.getByRole("alert")).not.toHaveTextContent("M4A");
    expect(screen.getByText(/M4A\/AAC\/OPUS need FFmpeg/)).toBeInTheDocument();
  });

  it("uses the conservative format list after format detection fails", () => {
    renderForm(fallbackFormats);
    selectFile(new File(["x"], "clip.xyz", { type: "application/octet-stream" }));
    expect(screen.getByRole("alert")).toHaveTextContent("WAV, FLAC, OGG, MP3");
    expect(screen.getByText(/Format detection is unavailable/)).toBeInTheDocument();
  });

  it.each([
    ["en", "That file type is not supported"],
    ["te", "ఈ ఫైల్ రకం మద్దతు లేదు"],
    ["hi", "यह फ़ाइल प्रकार समर्थित नहीं है"],
  ] as const)("localizes unsupported-file validation in %s", (language, message) => {
    renderForm(okFormats, language);
    selectFile(new File(["x"], "clip.txt", { type: "text/plain" }));
    expect(screen.getByRole("alert")).toHaveTextContent(message);
  });

  it("clears validation after a supported file is selected and submits it", async () => {
    const user = userEvent.setup();
    const onSubmit = renderForm(okFormats);
    selectFile(new File(["x"], "clip.txt", { type: "text/plain" }));
    expect(screen.getByRole("alert")).toBeInTheDocument();
    const supported = new File(["audio"], "clip.wav", { type: "audio/wav" });
    selectFile(supported);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Transcribe audio" }));
    expect(onSubmit).toHaveBeenCalledWith(supported);
  });

  it("shows the supported-format guidance near the upload control", () => {
    renderForm(okFormats);
    expect(screen.getByText(/Supported formats: WAV, MP3, OGG, FLAC, M4A, AAC, OPUS/)).toBeInTheDocument();
  });

  it("exposes an accessible cancellation action and explains cooperative stopping", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
    renderForm(okFormats, "en", true, onCancel, true);
    await user.click(screen.getByRole("button", { name: "Cancel transcription" }));
    expect(onCancel).toHaveBeenCalledOnce();
    expect(screen.getByText(
      "Cancellation requested. Active decoding or inference may finish first.",
    )).toBeInTheDocument();
  });
});
