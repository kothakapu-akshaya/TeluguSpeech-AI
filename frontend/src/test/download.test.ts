import { describe, expect, it, vi } from "vitest";
import { downloadText } from "../download";

describe("downloadText", () => {
  it("creates a UTF-8 text blob and triggers a download", () => {
    const createObjectURL = vi.fn(() => "blob:u");
    const revokeObjectURL = vi.fn();
    (URL as unknown as { createObjectURL: typeof createObjectURL }).createObjectURL = createObjectURL;
    (URL as unknown as { revokeObjectURL: typeof revokeObjectURL }).revokeObjectURL = revokeObjectURL;

    const click = vi.fn();
    const remove = vi.fn();
    vi.spyOn(document, "createElement").mockReturnValue({
      href: "",
      download: "",
      click,
      remove,
    } as unknown as HTMLAnchorElement);
    vi.spyOn(document.body, "appendChild").mockImplementation(() => null as unknown as Node);

    downloadText("transcript.txt", "హలో");

    expect(createObjectURL).toHaveBeenCalled();
    const blob = (createObjectURL.mock.calls[0] as unknown[])[0] as Blob;
    expect(blob.type).toBe("text/plain;charset=utf-8");
    expect(click).toHaveBeenCalled();
    expect(revokeObjectURL).toHaveBeenCalled();
  });
});
