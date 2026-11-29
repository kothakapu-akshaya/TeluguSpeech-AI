// Typed view of the single canonical registry consumed by backend and frontend.
// Source of truth: backend/src/teluguspeech/data/languages.json (single registry).
import registryJson from "../../backend/src/teluguspeech/data/languages.json";

export type CapabilityName =
  | "asr"
  | "direct_typing"
  | "phonetic_typing"
  | "translation"
  | "interface_localization";

export type TextDirection = "ltr" | "rtl";

export interface CapabilityState {
  advertised: boolean;
  implemented: boolean;
  runtime_verified: boolean;
  available: boolean;
  limitations: string;
}

export interface ScriptInfo {
  code: string;
  name: string;
}

export interface LanguageInfo {
  id: string;
  language_code: string;
  english_name: string;
  native_name: string;
  bcp47: string;
  script: ScriptInfo;
  direction: TextDirection;
  indictrans2_tag: string;
  indicxlit_code: string | null;
  capabilities: Record<CapabilityName, CapabilityState>;
}

export interface LanguageRegistry {
  schema_version: number;
  source: string;
  capability_fields: string[];
  pilot_verified_translation_targets: string[];
  notes: string[];
  languages: LanguageInfo[];
}

export const CAPABILITY_NAMES: CapabilityName[] = [
  "asr",
  "direct_typing",
  "phonetic_typing",
  "translation",
  "interface_localization",
];

export const LANGUAGE_REGISTRY = registryJson as LanguageRegistry;
export const LANGUAGES: LanguageInfo[] = LANGUAGE_REGISTRY.languages;

export const USER_FACING_LANGUAGE_EXCLUSIONS: ReadonlySet<string> = new Set(["mni-mtei", "sat"]);

export const SCHEDULED_LANGUAGE_CODES = new Set([
  "as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai",
  "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta",
  "te", "ur",
]);

const BY_ID = new Map(LANGUAGES.map((language) => [language.id, language]));
export const USER_FACING_LANGUAGES = LANGUAGES.filter(
  (language) => !USER_FACING_LANGUAGE_EXCLUSIONS.has(language.id),
);

export function getLanguage(id: string): LanguageInfo | undefined {
  return BY_ID.get(id);
}

export function isUserFacingLanguageEnabled(id: string): boolean {
  return BY_ID.has(id) && !USER_FACING_LANGUAGE_EXCLUSIONS.has(id);
}

export function languageLabel(language: LanguageInfo, choices: LanguageInfo[] = LANGUAGES): string {
  const englishName = language.english_name.replace(/\s+\([^)]*\)$/, "");
  const hasScriptVariants =
    choices.filter((choice) => choice.language_code === language.language_code).length > 1;
  const script = hasScriptVariants || language.id === "mni-beng"
    ? ` · ${language.script.name}`
    : "";
  return language.native_name === englishName
    ? language.native_name
    : `${language.native_name} (${englishName}${script})`;
}

export function directionFor(id: string): TextDirection {
  return getLanguage(id)?.direction ?? "ltr";
}

export function langAttribute(id: string): string {
  return getLanguage(id)?.bcp47 ?? id;
}

export function isAvailable(id: string, capability: CapabilityName): boolean {
  return getLanguage(id)?.capabilities[capability].available === true;
}

export function isRuntimeVerified(id: string, capability: CapabilityName): boolean {
  return getLanguage(id)?.capabilities[capability].runtime_verified === true;
}

export function supportedCapabilities(id: string): CapabilityName[] {
  const language = getLanguage(id);
  if (!language) return [];
  return CAPABILITY_NAMES.filter(
    (name) => language.capabilities[name].advertised && language.capabilities[name].available,
  );
}

/** Validate the canonical registry structure. Returns a list of errors (empty = valid). */
export function validateRegistry(registry: LanguageRegistry = LANGUAGE_REGISTRY): string[] {
  const errors: string[] = [];
  if (registry.schema_version !== 1) errors.push("unsupported schema_version");
  const ids = registry.languages.map((language) => language.id);
  if (ids.length !== new Set(ids).size) errors.push("duplicate language id");
  const bases = new Set(registry.languages.map((language) => language.language_code));
  const expected = new Set([...SCHEDULED_LANGUAGE_CODES, "en"]);
  if (bases.size !== expected.size || [...bases].some((code) => !expected.has(code))) {
    errors.push("registry must cover the 22 scheduled languages plus English");
  }
  for (const variant of ["ks-arab", "ks-deva", "sd-arab", "sd-deva", "mni-beng", "mni-mtei", "sat"]) {
    if (!ids.includes(variant)) errors.push(`missing script variant: ${variant}`);
  }
  for (const language of registry.languages) {
    if (!language.bcp47 || !language.indictrans2_tag) {
      errors.push(`${language.id}: missing bcp47 or IndicTrans2 tag`);
    }
    if (language.direction !== "ltr" && language.direction !== "rtl") {
      errors.push(`${language.id}: invalid direction`);
    }
    for (const name of CAPABILITY_NAMES) {
      const state = language.capabilities?.[name];
      if (!state) {
        errors.push(`${language.id}.${name}: missing capability`);
        continue;
      }
      if (state.available && !state.implemented) {
        errors.push(`${language.id}.${name}: available requires implemented`);
      }
      if (state.implemented && !state.advertised) {
        errors.push(`${language.id}.${name}: implemented requires advertised`);
      }
      if (typeof state.limitations !== "string" || state.limitations.length === 0) {
        errors.push(`${language.id}.${name}: missing limitations`);
      }
    }
  }
  const pilot = new Set(registry.pilot_verified_translation_targets);
  const expectedPilot = new Set([
    "bn", "en", "hi", "kn", "ml", "mr", "ta", "ur",
    "as", "brx", "doi", "gu", "ks-arab", "kok", "mai", "mni-mtei",
    "ne", "or", "pa", "sa", "sat", "sd-arab", "sd-deva",
  ]);
  if (pilot.size !== expectedPilot.size || [...pilot].some((code) => !expectedPilot.has(code))) {
    errors.push("pilot_verified_translation_targets mismatch");
  }
  for (const language of registry.languages) {
    const expectedVerified = pilot.has(language.id);
    if (language.capabilities.translation.runtime_verified !== expectedVerified) {
      errors.push(`${language.id}: translation verification disagrees with pilot list`);
    }
    const expectedEnabled = pilot.has(language.id);
    if (
      language.capabilities.translation.available !== expectedEnabled ||
      language.capabilities.translation.implemented !== expectedEnabled
    ) {
      errors.push(`${language.id}: translation availability disagrees with pilot targets`);
    }
  }
  return errors;
}
