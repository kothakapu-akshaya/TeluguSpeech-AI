interface Props {
  loading: boolean;
  error: string | null;
  success: boolean;
  feedback: string | null;
  t: (key: any) => string;
}

export function StatusMessage({ loading, error, success, feedback, t }: Props) {
  if (loading) return <div className="status" role="status" aria-live="polite">{t("loadingStatus")}</div>;
  if (error) return <div className="status error" role="alert" aria-live="assertive">{error}</div>;
  if (success) return <div className="status ok" role="status" aria-live="polite">{t("successStatus")}</div>;
  if (feedback) return <div className="status ok" role="status" aria-live="polite">{feedback}</div>;
  return <div className="status" />;
}
