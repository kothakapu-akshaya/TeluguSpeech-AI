import type { TranscribeSuccess } from "../types";
import { formatDuration, formatNumber, type TranslationKey } from "../i18n";

type Translate = (key: TranslationKey) => string;

interface Props {
  data: TranscribeSuccess | null;
  t: Translate;
  locale?: string;
}

export function MetaBar({ data, t, locale = "en" }: Props) {
  if (!data) return <div className="metadata" aria-live="polite" />;

  const metrics: { label: string; value: string }[] = [];
  if (typeof data.audio_duration_s === "number") {
    metrics.push({ label: t("audioDuration"), value: formatDuration(data.audio_duration_s, locale) });
  }
  if (typeof data.processing_time_s === "number") {
    metrics.push({ label: t("processingTime"), value: formatDuration(data.processing_time_s, locale) });
  }
  if (typeof data.real_time_factor === "number") {
    metrics.push({
      label: t("realTimeFactor"),
      value: formatNumber(data.real_time_factor, locale, {
        minimumFractionDigits: 2, maximumFractionDigits: 2,
      }),
    });
  }

  return (
    <div className="metadata" aria-label={t("metadataLabel")}>
      {metrics.map((metric) => (
        <div className="metric" key={metric.label}>
          <span>{metric.label}</span>
          <strong>{metric.value}</strong>
        </div>
      ))}
      {data.truncated && (
        <p className="truncation-warning">
          <span aria-hidden="true">!</span>
          {t("truncatedWarning")}
        </p>
      )}
    </div>
  );
}
