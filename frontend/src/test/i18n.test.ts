import { describe, expect, it } from "vitest";
import { TRANSLATION_KEYS, translate } from "../i18n";
import type { Language } from "../i18n";

describe("i18n completeness", () => {
  it("has identical keys across languages", () => {
    const langs: Language[] = ["en", "te", "hi"];
    for (const lang of langs) {
      for (const key of TRANSLATION_KEYS) {
        const v = translate(lang, key);
        expect(typeof v).toBe("string");
        expect(v.length).toBeGreaterThan(0);
      }
    }
  });

  it("interpolates {formats} placeholder in unsupportedFile", () => {
    const msg = translate("en", "unsupportedFile").replace("{formats}", "WAV, MP3");
    expect(msg).toContain("WAV, MP3");
  });
});
