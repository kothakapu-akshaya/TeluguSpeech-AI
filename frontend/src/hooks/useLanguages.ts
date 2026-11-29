// Runtime language availability from the additive discovery API.
// Falls back to the canonical registry if the request fails, so the UI still
// renders when the backend is older or temporarily unreachable.
import { useEffect, useState } from "react";
import { fetchLanguages } from "../api";
import { USER_FACING_LANGUAGES, type LanguageInfo } from "../languages";

export interface LanguageAvailability {
  availableTargets: LanguageInfo[];
  runtimeAvailable: boolean | null;
}

export function useLanguages(): LanguageAvailability {
  const [runtimeTargets, setRuntimeTargets] = useState<string[] | null>(null);
  const [runtimeAvailable, setRuntimeAvailable] = useState<boolean | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchLanguages(controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return;
        setRuntimeTargets(response.translation_runtime.available_targets);
        setRuntimeAvailable(response.translation_runtime.available);
      })
      .catch(() => {
        // Registry fallback; backend still enforces availability on requests.
      });
    return () => controller.abort();
  }, []);

  const staticTargets = USER_FACING_LANGUAGES.filter(
    (language) => language.capabilities.translation.available,
  );
  const availableTargets = runtimeTargets === null
    ? staticTargets
    : staticTargets.filter((language) => runtimeTargets.includes(language.id));
  return { availableTargets, runtimeAvailable };
}
