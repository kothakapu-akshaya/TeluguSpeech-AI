import { useEffect, useState } from "react";
import { downloadText } from "./download";
import { useFormats } from "./hooks/useFormats";
import { useLanguages } from "./hooks/useLanguages";
import { useLanguagePreferences } from "./hooks/useLanguagePreferences";
import { useTranscribe } from "./hooks/useTranscribe";
import { useTranslation } from "./hooks/useTranslation";
import { UploadForm } from "./components/UploadForm";
import { StatusMessage } from "./components/StatusMessage";
import { TranscriptPanel } from "./components/TranscriptPanel";
import { MetaBar } from "./components/MetaBar";
import { translate, type Language as InterfaceLanguage, type TranslationKey } from "./i18n";
import { LANGUAGES, directionFor, getLanguage, langAttribute } from "./languages";

type Theme = "dark" | "light";
type TranscriptView = "normalized" | "original" | "translated";

const THEME_STORAGE_KEY = "teluguspeech-theme";

const ERROR_KEYS: Record<string, TranslationKey> = {
  UNSUPPORTED_FORMAT: "unsupportedFormat",
  TOO_LARGE: "tooLarge",
  TOO_LONG: "tooLong",
  DECODE_FAILED: "decodeFailed",
  BUSY: "busy",
  INFERENCE_TIMEOUT: "inferenceTimeout",
  INFERENCE_FAILED: "inferenceFailed",
  MODEL_UNAVAILABLE: "modelUnavailable",
  NETWORK_ERROR: "networkError",
  MALFORMED_RESPONSE: "malformedResponse",
};

interface TranscriptState {
  /** Immutable raw ASR hypothesis. Never overwritten by edits or view changes. */
  original: string;
  /** Formatting-normalized copy. Never overwritten by edits or view changes. */
  normalized: string;
  /** Translated text, set only by an explicit successful translation request. */
  translated: string | null;
  view: TranscriptView;
  /** User edits are keyed by view so switching views preserves them. */
  edits: Partial<Record<TranscriptView, string>>;
}

const EMPTY_TRANSCRIPT: TranscriptState = {
  original: "",
  normalized: "",
  translated: null,
  view: "normalized",
  edits: {},
};

function baseForView(state: TranscriptState, view: TranscriptView): string {
  if (view === "original") return state.original;
  if (view === "translated") return state.translated ?? "";
  return state.normalized;
}

function initialTheme(): Theme {
  return window.localStorage.getItem(THEME_STORAGE_KEY) === "light" ? "light" : "dark";
}

function BrandMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 32 32" focusable="false">
        <path d="M5 17h3l2.2-7 4.1 14 3.1-10 2.2 6H27" />
      </svg>
    </span>
  );
}

function App() {
  const formats = useFormats();
  const { status, data, error, run, loading } = useTranscribe();
  const prefs = useLanguagePreferences();
  const { availableTargets, runtimeAvailable } = useLanguages();
  const translation = useTranslation();
  const [transcriptState, setTranscriptState] = useState<TranscriptState>(EMPTY_TRANSCRIPT);
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [feedback, setFeedback] = useState<string | null>(null);
  const t = (key: TranslationKey) => translate(prefs.interfaceLanguage, key);

  const { view } = transcriptState;
  const currentText = transcriptState.edits[view] ?? baseForView(transcriptState, view);
  const canResetEdits = Object.keys(transcriptState.edits).length > 0;
  const preferredTarget = prefs.translationTarget ?? "hi";
  const targetId = availableTargets.some((language) => language.id === preferredTarget)
    ? preferredTarget
    : (availableTargets[0]?.id ?? preferredTarget);
  const languageForView =
    view === "translated" ? targetId : prefs.typingLanguage;
  const direction = directionFor(languageForView);
  const lang = langAttribute(languageForView);
  const normalizationMessage = data
    ? transcriptState.original === transcriptState.normalized
      ? t("normalizationUnchanged")
      : t("normalizationApplied")
    : null;

  const sourceView: TranscriptView =
    view === "translated" ? (translation.data?.sourceView ?? "normalized") : view;
  const sourceText = transcriptState.edits[sourceView] ?? baseForView(transcriptState, sourceView);
  const translatedSourceView = translation.data?.sourceView ?? "normalized";
  const translatedSourceText =
    transcriptState.edits[translatedSourceView] ?? baseForView(transcriptState, translatedSourceView);
  const translationStale = Boolean(
    translation.data && translation.data.sourceText !== translatedSourceText,
  );

  useEffect(() => {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    if (data) {
      const original = data.transcript ?? "";
      const normalized = data.normalized_transcript ?? original;
      setTranscriptState({ original, normalized, translated: null, view: "normalized", edits: {} });
      translation.clear();
      setFeedback(null);
    }
  }, [data]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (translation.data) {
      const text = translation.data.translation;
      setTranscriptState((state) => state.translated === text ? state : { ...state, translated: text });
    }
  }, [translation.data]);

  useEffect(() => {
    if (status === "loading" || status === "error") {
      setTranscriptState(EMPTY_TRANSCRIPT);
      translation.clear();
    }
  }, [status]); // eslint-disable-line react-hooks/exhaustive-deps

  function handleToggleOriginal() {
    setTranscriptState((state) => ({
      ...state,
      view: state.view === "original" ? "normalized" : "original",
    }));
    setFeedback(null);
  }

  function handleToggleTranslated() {
    setTranscriptState((state) => ({
      ...state,
      view: state.view === "translated" ? "normalized" : "translated",
    }));
    setFeedback(null);
  }

  function handleResetEdits() {
    setTranscriptState((state) => ({ ...state, edits: {} }));
    setFeedback(null);
  }

  function handleTranslate() {
    if (!sourceText.trim() || translation.loading) return;
    setFeedback(null);
    void translation.run(sourceText, "te", targetId, sourceView);
  }

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(currentText);
      setFeedback(t("copied"));
    } catch {
      setFeedback(t("copyFailed"));
    }
  }

  function handleDownload() {
    downloadText("transcript.txt", currentText);
  }

  async function handleCopyTranslated() {
    if (!translation.data) return;
    try {
      await navigator.clipboard.writeText(translation.data.translation);
      setFeedback(t("copied"));
    } catch {
      setFeedback(t("copyFailed"));
    }
  }

  const errorMessage = error
    ? `${t(ERROR_KEYS[error.code] ?? "genericError")}${error.requestId ? ` (request ${error.requestId})` : ""}`
    : null;
  const translationError = translation.error
    ? `${translation.error.message}${translation.error.requestId ? ` (request ${translation.error.requestId})` : ""}`
    : null;

  return (
    <main className="page-shell">
      <section className="workspace" aria-label={t("audioWorkspaceLabel")}>
        <header className="app-header">
          <div className="brand">
            <BrandMark />
            <div className="brand-copy">
              <h1>TeluguSpeech-AI</h1>
              <p>{t("appSubtitle")}</p>
            </div>
          </div>
          <div className="header-controls">
            <label className="visually-hidden" htmlFor="interface-language">{t("languageLabel")}</label>
            <select
              id="interface-language"
              className="language-select"
              value={prefs.interfaceLanguage}
              onChange={(event) => {
                setFeedback(null);
                prefs.setInterfaceLanguage(event.target.value as InterfaceLanguage);
              }}
            >
              {LANGUAGES.filter((language) => language.capabilities.interface_localization.available).map(
                (language) => (
                  <option key={language.id} value={language.id}>
                    {language.english_name === language.native_name
                      ? language.native_name
                      : `${language.native_name} (${language.english_name})`}
                  </option>
                ),
              )}
            </select>
            <label className="visually-hidden" htmlFor="typing-language">{t("typingLanguageLabel")}</label>
            <select
              id="typing-language"
              className="language-select"
              value={prefs.typingLanguage}
              onChange={(event) => prefs.setTypingLanguage(event.target.value)}
            >
              {LANGUAGES.filter((language) => language.capabilities.direct_typing.available).map(
                (language) => (
                  <option key={language.id} value={language.id}>
                    {language.native_name} ({language.english_name})
                  </option>
                ),
              )}
            </select>
            <span className="typing-hint">{t("typingLanguageHint")}</span>
            <button
              className="theme-toggle"
              type="button"
              aria-label={t(theme === "dark" ? "themeDark" : "themeLight")}
              title={t(theme === "dark" ? "themeDark" : "themeLight")}
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            >
              <span aria-hidden="true">{theme === "dark" ? "☼" : "☾"}</span>
            </button>
          </div>
        </header>

        <div className="intro">
          <h2>{t("introHeading")}</h2>
          <p className="intro-description">{t("introDescription")}</p>
        </div>

        <section className="upload-section" aria-labelledby="upload-heading">
          <h3 id="upload-heading">{t("uploadHeading")}</h3>
          <UploadForm
            formats={formats}
            loading={loading}
            onSubmit={(file) => {
              setFeedback(null);
              void run(file);
            }}
            t={t}
          />
        </section>

        <StatusMessage
          loading={loading}
          error={errorMessage}
          success={status === "success"}
          feedback={feedback}
          t={t}
        />

        <section className="translation-section" aria-labelledby="translation-heading">
          <h3 id="translation-heading">{t("translationHeading")}</h3>
          <div className="translation-controls">
            <label htmlFor="translation-source">{t("sourceLanguageLabel")}</label>
            <select id="translation-source" className="language-select" value="te" disabled>
              <option value="te">తెలుగు (Telugu)</option>
            </select>
            <label htmlFor="translation-target">{t("targetLanguageLabel")}</label>
            <select
              id="translation-target"
              className="language-select"
              value={targetId}
              onChange={(event) => prefs.setTranslationTarget(event.target.value)}
            >
              {availableTargets.map((language) => (
                <option key={language.id} value={language.id}>
                  {language.native_name} ({language.english_name})
                </option>
              ))}
            </select>
            <button className="primary" type="button" disabled={!sourceText.trim() || translation.loading}
                    onClick={handleTranslate}>
              {translation.loading ? t("translating") : t("translate")}
            </button>
            {translation.loading && (
              <button className="secondary" type="button" onClick={translation.cancel}>
                {t("cancelTranslation")}
              </button>
            )}
            {translation.error && (
              <button className="secondary" type="button" onClick={handleTranslate}>
                {t("retryTranslation")}
              </button>
            )}
          </div>
          {translation.loading && <p className="translation-status" role="status">{t("translating")}</p>}
          {translationError && <p className="translation-status error" role="alert">{translationError}</p>}
          {translationStale && <p className="translation-status" role="status">{t("translationStale")}</p>}
          {translation.data && (
            <div className="translation-result">
              <p className="translation-labels">
                {t("sourceLanguageLabel")}: {getLanguage(translation.data.source_language)?.native_name ?? translation.data.source_language}
                {" — "}
                {t("targetLanguageLabel")}: {getLanguage(translation.data.target_language)?.native_name ?? translation.data.target_language}
              </p>
              {translation.data.model_id === "identity" && (
                <p className="translation-note">{t("identityNote")}</p>
              )}
              <button className="secondary" type="button" onClick={handleToggleTranslated}>
                {t(view === "translated" ? "showSource" : "showTranslated")}
              </button>
              <button className="secondary" type="button" onClick={() => void handleCopyTranslated()}>
                {t("copyTranslated")}
              </button>
              <button className="secondary" type="button"
                      onClick={() => downloadText("translated.txt", translation.data!.translation)}>
                {t("downloadTranslated")}
              </button>
            </div>
          )}
          {availableTargets.length === 0 && (
            <p className="translation-note">
              {t(runtimeAvailable === false ? "translationUnavailable" : "unavailableTarget")}
            </p>
          )}
        </section>

        <TranscriptPanel
          value={currentText}
          onChange={(value) =>
            setTranscriptState((state) => ({
              ...state,
              edits: { ...state.edits, [state.view]: value },
            }))
          }
          onCopy={() => void handleCopy()}
          onDownload={handleDownload}
          canDownload={currentText.trim().length > 0}
          originalAvailable={Boolean(data)}
          showOriginal={view === "original"}
          onToggleOriginal={handleToggleOriginal}
          direction={direction}
          lang={lang}
          normalizationMessage={normalizationMessage}
          edited={Object.prototype.hasOwnProperty.call(transcriptState.edits, view)}
          onResetEdits={handleResetEdits}
          canResetEdits={canResetEdits}
          t={t}
        />
        <MetaBar data={data} t={t} locale={langAttribute(prefs.interfaceLanguage)} />
      </section>
    </main>
  );
}

export default App;
