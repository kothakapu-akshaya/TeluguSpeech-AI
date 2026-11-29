import type { ReactNode } from "react";
import type { TranslationKey } from "../i18n";

interface Props {
  loading: boolean;
  error: ReactNode;
  success: boolean;
  feedback: string | null;
  t: (key: TranslationKey) => string;
}

export function StatusMessage({ loading, error, success, feedback, t }: Props) {
  if (loading) {
    return (
      <div className="status-message" role="status" aria-live="polite">
        <span className="spinner" aria-hidden="true" />
        {t("loadingStatus")}
      </div>
    );
  }
  if (error) return <div className="status-message error" role="alert">{error}</div>;
  if (success) return <div className="status-message success" role="status">{t("successStatus")}</div>;
  if (feedback) return <div className="status-message success" role="status">{feedback}</div>;
  return <div className="status-message" aria-live="polite" />;
}
