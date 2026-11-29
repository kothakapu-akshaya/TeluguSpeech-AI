// Locale loading and public i18n API. The canonical schema lives in ./schema.
import { english, TRANSLATION_KEYS, type TranslationKey, type TranslationDictionary } from "./schema";
import { dictionary as locas } from "../locales/as";
import { dictionary as locbn } from "../locales/bn";
import { dictionary as locdoi } from "../locales/doi";
import { dictionary as locen } from "../locales/en";
import { dictionary as locgu } from "../locales/gu";
import { dictionary as lochi } from "../locales/hi";
import { dictionary as lockn } from "../locales/kn";
import { dictionary as locks_arab } from "../locales/ks-arab";
import { dictionary as locmai } from "../locales/mai";
import { dictionary as locml } from "../locales/ml";
import { dictionary as locne } from "../locales/ne";
import { dictionary as locpa } from "../locales/pa";
import { dictionary as locsa } from "../locales/sa";
import { dictionary as locsd_deva } from "../locales/sd-deva";
import { dictionary as locta } from "../locales/ta";
import { dictionary as locte } from "../locales/te";
import { dictionary as locur } from "../locales/ur";

export type Language = "as" | "bn" | "doi" | "en" | "gu" | "hi" | "kn" | "ks-arab" | "mai" | "ml" | "ne" | "pa" | "sa" | "sd-deva" | "ta" | "te" | "ur";
export type { TranslationKey, TranslationDictionary };
export { TRANSLATION_KEYS };

export const INTERFACE_LOCALES: Language[] = ["as", "bn", "doi", "en", "gu", "hi", "kn", "ks-arab", "mai", "ml", "ne", "pa", "sa", "sd-deva", "ta", "te", "ur"] as Language[];

const dictionaries: Record<Language, TranslationDictionary> = {
  "as": locas,
  "bn": locbn,
  "doi": locdoi,
  "en": locen,
  "gu": locgu,
  "hi": lochi,
  "kn": lockn,
  "ks-arab": locks_arab,
  "mai": locmai,
  "ml": locml,
  "ne": locne,
  "pa": locpa,
  "sa": locsa,
  "sd-deva": locsd_deva,
  "ta": locta,
  "te": locte,
  "ur": locur
};

export function isInterfaceLanguage(value: string | null | undefined): value is Language {
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(dictionaries, value);
}

export function translate(language: Language, key: TranslationKey): string {
  return dictionaries[language]?.[key] ?? english[key];
}

export function formatNumber(value: number, locale: string, options?: Intl.NumberFormatOptions): string {
  try { return new Intl.NumberFormat(locale, options).format(value); }
  catch { return new Intl.NumberFormat("en", options).format(value); }
}

export function formatDuration(seconds: number, locale: string): string {
  return `${formatNumber(seconds, locale, { maximumFractionDigits: 1 })} s`;
}

export function formatBytes(bytes: number, locale: string): string {
  const mb = bytes / (1024 * 1024);
  return `${formatNumber(mb, locale, { maximumFractionDigits: 1 })} MB`;
}
