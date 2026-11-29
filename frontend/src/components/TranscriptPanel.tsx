import type { TextDirection } from "../languages";
import type { TranslationKey } from "../i18n";

type Translate = (key: TranslationKey) => string;

interface Props {
  value: string;
  onChange: (value: string) => void;
  onCopy: () => void;
  onDownload: () => void;
  canDownload: boolean;
  originalAvailable?: boolean;
  showOriginal?: boolean;
  onToggleOriginal?: () => void;
  t: Translate;
  // Direction/lang come from the canonical language registry.
  direction?: TextDirection;
  lang?: string;
  normalizationMessage?: string | null;
  edited?: boolean;
  onResetEdits?: () => void;
  canResetEdits?: boolean;
}

export function TranscriptPanel({
  value,
  onChange,
  onCopy,
  onDownload,
  canDownload,
  originalAvailable = false,
  showOriginal = false,
  onToggleOriginal,
  t,
  direction = "ltr",
  lang = "te-IN",
  normalizationMessage = null,
  edited = false,
  onResetEdits,
  canResetEdits = false,
}: Props) {
  return (
    <section className="transcript-section" aria-labelledby="transcript-heading">
      <div className="transcript-header">
        <div>
          <h3 id="transcript-heading">{t("transcriptHeading")}</h3>
          <p>{t("transcriptHint")}</p>
          <p className="formatting-note" id="transcript-hint">{t("formattingNote")}</p>
        </div>
        <div className="transcript-actions">
          {originalAvailable && onToggleOriginal && (
            <button className="secondary" type="button" onClick={onToggleOriginal}>
              {t(showOriginal ? "showNormalized" : "showOriginal")}
            </button>
          )}
          {canResetEdits && onResetEdits && (
            <button className="secondary" type="button" onClick={onResetEdits}>
              {t("resetEdits")}
            </button>
          )}
          <button className="secondary" type="button" disabled={!canDownload} onClick={onCopy}>
            {t("copy")}
          </button>
          <button className="secondary" type="button" disabled={!canDownload} onClick={onDownload}>
            {t("download")}
          </button>
        </div>
      </div>
      {normalizationMessage && (
        <p className="normalization-feedback" id="transcript-normalization" role="status" aria-live="polite">
          {normalizationMessage}
        </p>
      )}
      <label className="visually-hidden" htmlFor="transcript">{t("transcriptLabel")}</label>
      <textarea
        id="transcript"
        rows={6}
        dir={direction}
        lang={lang}
        aria-describedby={normalizationMessage ? "transcript-hint transcript-normalization" : "transcript-hint"}
        placeholder={t("transcriptPlaceholder")}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        spellCheck
      />
      {edited && <span className="edited-flag" aria-label={t("edited")}>{t("edited")}</span>}
      {!value && <p className="empty-transcript">{t("emptyTranscript")}</p>}
    </section>
  );
}
