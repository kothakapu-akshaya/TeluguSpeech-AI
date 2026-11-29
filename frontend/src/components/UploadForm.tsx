import { useEffect, useRef, useState } from "react";
import type { FormatState } from "../types";
import type { TranslationKey } from "../i18n";
import { FormatGuidance } from "./FormatGuidance";

type Translate = (key: TranslationKey) => string;

interface Props {
  formats: FormatState;
  loading: boolean;
  onSubmit: (file: File) => void;
  onCancel: () => void;
  cancellationRequested?: boolean;
  t: Translate;
}

const FALLBACK_EXTENSIONS = [".wav", ".flac", ".ogg", ".mp3"];
const MAX_FILE_SIZE = 15 * 1024 * 1024;

function extensionsFor(formats: FormatState): string[] {
  const extensions = (formats.accept || "")
    .split(",")
    .map((extension) => extension.trim().toLowerCase())
    .filter(Boolean);
  return extensions.length > 0 ? extensions : FALLBACK_EXTENSIONS;
}

function formatNames(extensions: string[]): string {
  return extensions.map((extension) => extension.replace(/^\./, "").toUpperCase()).join(", ");
}

export function UploadForm({
  formats,
  loading,
  onSubmit,
  onCancel,
  cancellationRequested = false,
  t,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [clientError, setClientError] = useState<"choose" | "unsupported" | "tooLarge" | null>(null);
  const [dragging, setDragging] = useState(false);
  const extensions = extensionsFor(formats);
  const names = formatNames(extensions);

  useEffect(() => {
    if (selectedFile) setClientError(validate(selectedFile));
  }, [formats.accept, selectedFile]);

  function validate(file: File): "unsupported" | "tooLarge" | null {
    if (!extensions.some((extension) => file.name.toLowerCase().endsWith(extension))) {
      return "unsupported";
    }
    if (file.size > MAX_FILE_SIZE) return "tooLarge";
    return null;
  }

  function setFile(file: File | undefined) {
    setSelectedFile(file ?? null);
    setClientError(file ? validate(file) : null);
  }

  function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!selectedFile) {
      setClientError("choose");
      return;
    }
    const validationError = validate(selectedFile);
    if (validationError) {
      setClientError(validationError);
      return;
    }
    setClientError(null);
    onSubmit(selectedFile);
  }

  function clientErrorText(): string {
    if (clientError === "choose") return t("chooseAudio");
    if (clientError === "tooLarge") return t("fileTooLarge");
    return t("unsupportedFile").replace("{formats}", names);
  }

  return (
    <form className="upload-form" id="uploadForm" onSubmit={handleSubmit} noValidate>
      <label className="visually-hidden" htmlFor="audio">{t("audioLabel")}</label>
      <div
        className={`drop-zone${dragging ? " is-dragging" : ""}`}
        onDragEnter={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
        }}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          const file = event.dataTransfer.files[0];
          setFile(file);
          if (file && inputRef.current) {
            const transfer = new DataTransfer();
            transfer.items.add(file);
            inputRef.current.files = transfer.files;
          }
        }}
      >
        <input
          className="file-input"
          type="file"
          id="audio"
          name="audio"
          accept={formats.accept || FALLBACK_EXTENSIONS.join(",")}
          ref={inputRef}
          disabled={loading}
          onChange={(event) => setFile(event.currentTarget.files?.[0])}
        />
        <div className="upload-icon" aria-hidden="true">↑</div>
        <p className="drop-title">{dragging ? t("dropPromptActive") : t("dropPrompt")}</p>
        <p className="drop-caption">{t("dropHint")}</p>
        <button
          className="secondary browse-button"
          type="button"
          disabled={loading}
          onClick={() => inputRef.current?.click()}
        >
          {t("browse")}
        </button>
        {selectedFile && (
          <div className="selected-file" aria-live="polite">
            <span className="file-indicator" aria-hidden="true">♪</span>
            <span className="file-details">
              <strong dir="auto">{selectedFile.name}</strong>
              <small>{t("selectedFile")} · {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</small>
            </span>
          </div>
        )}
      </div>
      <FormatGuidance formats={formats} t={t} />
      {clientError && (
        <p className="validation-message" role="alert">
          <span aria-hidden="true">!</span>
          {clientErrorText()}
        </p>
      )}
      <div className="upload-actions">
        <button type="submit" className="primary transcribe-button" disabled={loading}>
          {loading && <span className="spinner" aria-hidden="true" />}
          {loading ? t("transcribing") : t("transcribe")}
        </button>
        {loading && (
          <button type="button" className="secondary" onClick={onCancel}>
            {t("cancelTranscription")}
          </button>
        )}
      </div>
      {cancellationRequested && (
        <p className="cancel-requested" role="status">
          {t("transcriptionCancelRequested")}
        </p>
      )}
    </form>
  );
}
