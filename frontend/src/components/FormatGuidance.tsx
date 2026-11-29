import type { TranslationKey } from "../i18n";
import type { FormatState } from "../types";

type Translate = (key: TranslationKey) => string;

interface Props {
  formats: FormatState;
  t: Translate;
}

export function FormatGuidance({ formats, t }: Props) {
  if (formats.status === "loading") {
    return <p className="format-guidance" role="status">{t("supportedLoading")}</p>;
  }

  const extensions = (formats.accept || ".wav,.flac,.ogg,.mp3")
    .split(",")
    .map((extension) => extension.trim().replace(/^\./, "").toUpperCase())
    .filter(Boolean);
  const guidance = [
    `${t("supportedIntro")} ${extensions.join(", ")}.`,
    t("supportedLimit"),
    t("shortClip"),
    ...(formats.ffmpegAvailable ? [] : [t("ffmpegUnavailable")]),
    ...(formats.detectionFailed ? [t("formatsUnconfirmed")] : []),
  ].join(" ");

  return (
    <p className={`format-guidance${formats.status === "error" ? " notice" : ""}`} role="status">
      {formats.status === "error" && <span>{t("formatsUnavailable")} </span>}
      {guidance}
    </p>
  );
}
