import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";
import {
  INTERFACE_LOCALES,
  TRANSLATION_KEYS,
  formatBytes,
  formatDuration,
  formatNumber,
  isInterfaceLanguage,
  translate,
} from "../i18n";

function formatsResponse() {
  return new Response(JSON.stringify({ soundfile: ["wav"], ffmpeg_available: false }), {
    status: 200, headers: { "content-type": "application/json" },
  });
}

function languagesResponse() {
  return new Response(JSON.stringify({
    schema_version: 1,
    languages: [{ id: "te", bcp47: "te-IN", capabilities: {} }],
    scripts: [], capability_fields: [], pilot_verified_translation_targets: [],
    translation_runtime: { available: true, available_targets: ["hi", "as"], loaded_checkpoint: null, worker_running: false },
    translation_service: { available: true }, notes: [],
  }), { status: 200, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  window.localStorage.clear();
  document.documentElement.dataset.theme = "dark";
  document.documentElement.lang = "en";
  document.documentElement.dir = "ltr";
  vi.stubGlobal("fetch", vi.fn((url: string) => {
    if (url === "/api/formats") return Promise.resolve(formatsResponse());
    if (url === "/api/languages") return Promise.resolve(languagesResponse());
    return Promise.reject(new Error("unexpected request"));
  }));
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
  document.documentElement.dir = "ltr";
});

describe("dictionary completeness", () => {
  it("has 86 canonical keys and complete enabled dictionaries", () => {
    expect(TRANSLATION_KEYS).toHaveLength(86);
    expect(INTERFACE_LOCALES).toHaveLength(17);
    for (const locale of INTERFACE_LOCALES) {
      for (const key of TRANSLATION_KEYS) {
        expect(translate(locale, key).length).toBeGreaterThan(0);
      }
    }
  });

  it("preserves the interpolation placeholder in every locale", () => {
    for (const locale of INTERFACE_LOCALES) {
      expect(translate(locale, "unsupportedFile")).toContain("{formats}");
    }
  });

  it("falls back safely for unknown locales", () => {
    expect(isInterfaceLanguage("not-a-locale")).toBe(false);
    expect(isInterfaceLanguage(null)).toBe(false);
    expect(translate("not-a-locale" as never, "translate")).toBe("Translate");
  });
});

describe("locale selection and document direction", () => {
  it("switches interface language immediately without network calls", async () => {
    const user = userEvent.setup();
    render(<App />);
    const before = vi.mocked(fetch).mock.calls.length;
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "as");
    expect(screen.getByRole("heading", { name: translate("as", "introHeading") })).toBeInTheDocument();
    expect(vi.mocked(fetch).mock.calls.length).toBe(before);
    expect(window.localStorage.getItem("teluguspeech-language")).toBe("as");
  });

  it("sets BCP 47 lang and RTL direction for Arabic-script locales", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "ks-arab");
    expect(document.documentElement.lang).toBe("ks-Arab-IN");
    expect(document.documentElement.dir).toBe("rtl");
    expect(screen.getByRole("heading", { name: translate("ks-arab", "introHeading") })).toBeInTheDocument();
  });

  it("selects Urdu with RTL document direction and Tamil with LTR", async () => {
    const user = userEvent.setup();
    render(<App />);
    const selector = screen.getByRole("combobox", { name: "Interface language" });
    await user.selectOptions(selector, "ur");
    expect(document.documentElement.lang).toBe("ur-IN");
    expect(document.documentElement.dir).toBe("rtl");
    await user.selectOptions(selector, "ta");
    expect(document.documentElement.lang).toBe("ta-IN");
    expect(document.documentElement.dir).toBe("ltr");
  });

  it("falls back to English for an outdated stored preference", async () => {
    window.localStorage.setItem("teluguspeech-language", "xx");
    render(<App />);
    expect(screen.getByRole("heading", { name: "Convert Speech into Text" })).toBeInTheDocument();
    expect(document.documentElement.lang).toBe("en");
    expect(document.documentElement.dir).toBe("ltr");
  });

  it("keeps transcript direction independent of RTL interface", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "ks-arab");
    const editor = document.getElementById("transcript") as HTMLTextAreaElement;
    expect(editor.getAttribute("dir")).toBe("ltr");
    expect(editor.getAttribute("lang")).toBe("te-IN");
  });

  it("shows only enabled dictionaries in the selector", async () => {
    render(<App />);
    const options = Array.from(
      (screen.getByRole("combobox", { name: "Interface language" }) as HTMLSelectElement).options,
    ).map((option) => option.value);
    expect(options).toHaveLength(17);
    expect(options).toContain("ur");
    expect(options).toContain("ta");
    expect(options).not.toContain("ks-deva");
  });

  it("preserves translation target and theme across interface changes", async () => {
    const user = userEvent.setup();
    render(<App />);
    const target = screen.getByLabelText("Translate to") as HTMLSelectElement;
    await user.selectOptions(target, "as");
    await user.click(screen.getByRole("button", { name: "Switch to light theme" }));
    await user.selectOptions(screen.getByRole("combobox", { name: "Interface language" }), "hi");
    expect((screen.getByLabelText("अनुवाद लक्ष्य") as HTMLSelectElement).value).toBe("as");
    expect(document.documentElement.dataset.theme).toBe("light");
  });
});

describe("locale-aware formatting", () => {
  it("formats numbers and durations with Intl and a safe fallback", () => {
    expect(formatNumber(1.25, "en", { minimumFractionDigits: 2 })).toBe("1.25");
    expect(formatDuration(1, "en")).toBe("1 s");
    expect(formatDuration(0.1, "en")).toBe("0.1 s");
    expect(formatBytes(15 * 1024 * 1024, "en")).toBe("15 MB");
    expect(formatNumber(1, "not-a-real-locale")).toBe("1");
  });
});
