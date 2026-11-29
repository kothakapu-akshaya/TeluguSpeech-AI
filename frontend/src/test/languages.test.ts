import { describe, expect, it } from "vitest";
import {
  LANGUAGES,
  LANGUAGE_REGISTRY,
  USER_FACING_LANGUAGES,
  USER_FACING_LANGUAGE_EXCLUSIONS,
  directionFor,
  getLanguage,
  isUserFacingLanguageEnabled,
  languageLabel,
  langAttribute,
  supportedCapabilities,
  validateRegistry,
} from "../languages";

describe("canonical language registry", () => {
  it("is internally consistent and single-source", () => {
    expect(validateRegistry()).toEqual([]);
    expect(LANGUAGE_REGISTRY.schema_version).toBe(1);
    expect(LANGUAGES).toHaveLength(26);
    expect(new Set(LANGUAGES.map((language) => language.language_code)).size).toBe(23);
  });

  it("represents distinct script variants explicitly", () => {
    const ids = LANGUAGES.map((language) => language.id);
    for (const id of ["ks-arab", "ks-deva", "sd-arab", "sd-deva", "mni-beng", "mni-mtei", "sat"]) {
      expect(ids).toContain(id);
    }
    expect(getLanguage("ks-arab")?.direction).toBe("rtl");
    expect(getLanguage("ks-deva")?.direction).toBe("ltr");
    expect(getLanguage("sat")?.script.code).toBe("Olck");
  });

  it("excludes only the approved options from user-facing languages", () => {
    expect([...USER_FACING_LANGUAGE_EXCLUSIONS].sort()).toEqual(["mni-mtei", "sat"]);
    expect(USER_FACING_LANGUAGES.map((language) => language.id)).toEqual(
      LANGUAGES.map((language) => language.id).filter(
        (id) => !USER_FACING_LANGUAGE_EXCLUSIONS.has(id),
      ),
    );
    expect(USER_FACING_LANGUAGES).toHaveLength(24);
    expect(isUserFacingLanguageEnabled("mni-mtei")).toBe(false);
    expect(isUserFacingLanguageEnabled("sat")).toBe(false);
    expect(isUserFacingLanguageEnabled("mni-beng")).toBe(true);
    expect(languageLabel(getLanguage("mni-beng")!, USER_FACING_LANGUAGES))
      .toContain("Manipuri · Bengali");
  });

  it("exposes capability states without implying unavailable services", () => {
    expect(getLanguage("te")?.capabilities.asr.runtime_verified).toBe(true);
    expect(getLanguage("ur")?.capabilities.translation.runtime_verified).toBe(true);
    expect(getLanguage("ur")?.capabilities.translation.available).toBe(true);
    expect(getLanguage("ks-deva")?.capabilities.translation.runtime_verified).toBe(false);
    expect(getLanguage("ks-deva")?.capabilities.translation.available).toBe(false);
    expect(getLanguage("as")?.capabilities.translation.available).toBe(true);
    expect(getLanguage("te")?.capabilities.phonetic_typing.available).toBe(false);
    expect(supportedCapabilities("te")).toContain("asr");
    expect(supportedCapabilities("te")).not.toContain("translation");
    expect(supportedCapabilities("te")).not.toContain("phonetic_typing");
  });

  it("maps registry entries to lang and dir attributes", () => {
    expect(directionFor("ur")).toBe("rtl");
    expect(langAttribute("ur")).toBe("ur-IN");
    expect(directionFor("te")).toBe("ltr");
    expect(langAttribute("te")).toBe("te-IN");
  });

  it("uses concise names while retaining script distinctions for available variants", () => {
    const sindhiTargets = LANGUAGES.filter((language) => language.language_code === "sd");
    expect(languageLabel(getLanguage("sd-arab")!, sindhiTargets)).toContain("Sindhi · Arabic");
    expect(languageLabel(getLanguage("te")!)).toBe("తెలుగు (Telugu)");
  });
});
