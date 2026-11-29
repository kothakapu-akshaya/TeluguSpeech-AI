// Independent language preferences. Only the interface language is persisted,
// matching the existing application behavior. No transcript is ever persisted.
import { useEffect, useState } from "react";
import { isInterfaceLanguage, translate, type Language } from "../i18n";
import { directionFor, langAttribute } from "../languages";

const LANGUAGE_STORAGE_KEY = "teluguspeech-language";

function initialLanguage(): Language {
  const saved = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
  return isInterfaceLanguage(saved) ? saved : "en";
}

export interface LanguagePreferences {
  interfaceLanguage: Language;
  setInterfaceLanguage: (language: Language) => void;
  typingLanguage: string;
  setTypingLanguage: (id: string) => void;
  translationTarget: string | null;
  setTranslationTarget: (id: string | null) => void;
}

export function useLanguagePreferences(): LanguagePreferences {
  const [interfaceLanguage, setInterfaceLanguage] = useState<Language>(initialLanguage);
  const [typingLanguage, setTypingLanguage] = useState<string>("te");
  const [translationTarget, setTranslationTarget] = useState<string | null>("hi");

  useEffect(() => {
    window.localStorage.setItem(LANGUAGE_STORAGE_KEY, interfaceLanguage);
    document.documentElement.lang = langAttribute(interfaceLanguage);
    document.documentElement.dir = directionFor(interfaceLanguage);
    document.title = translate(interfaceLanguage, "documentTitle");
  }, [interfaceLanguage]);

  return {
    interfaceLanguage,
    setInterfaceLanguage,
    typingLanguage,
    setTypingLanguage,
    translationTarget,
    setTranslationTarget,
  };
}
