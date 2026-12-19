import { describe, expect, it } from "bun:test";

const { createPlugin, permissionFlags } = await import("../index.js");

describe("gemini permissionFlags (BOFF-25846)", () => {
  it("plan → --approval-mode plan (read-only)", () => {
    expect(permissionFlags("plan")).toEqual(["--approval-mode", "plan"]);
  });

  it("acceptEdits → --approval-mode auto_edit", () => {
    expect(permissionFlags("acceptEdits")).toEqual([
      "--approval-mode",
      "auto_edit",
    ]);
  });

  it("fullAuto → --approval-mode yolo", () => {
    expect(permissionFlags("fullAuto")).toEqual(["--approval-mode", "yolo"]);
  });

  it("undefined defaults to auto_edit and unknown throws cleanly", () => {
    expect(permissionFlags(undefined)).toEqual([
      "--approval-mode",
      "auto_edit",
    ]);
    expect(() => permissionFlags("bogus" as never)).toThrow(
      /does not support permissionMode/i,
    );
  });

  it("declares supportedPermissionModes per mode (CLI enforces all 3, SDK is chat-only)", async () => {
    const plugin = createPlugin({ name: "test", dataDir: "/tmp" });
    const provider = plugin.providers!.ai!;

    expect(provider.getSupportedPermissionModes?.("cli")).toEqual([
      "plan",
      "acceptEdits",
      "fullAuto",
    ]);
    expect(provider.getSupportedPermissionModes?.("sdk")).toEqual([]);

    provider.setMode?.("cli");
    expect(provider.getCapabilities?.().supportedPermissionModes).toEqual([
      "plan",
      "acceptEdits",
      "fullAuto",
    ]);

    provider.setMode?.("sdk");
    expect(provider.getCapabilities?.().supportedPermissionModes).toEqual([]);

    await expect(
      provider.createSession({
        name: "bad",
        agentType: "gemini",
        permissionMode: "bogus" as never,
      }),
    ).rejects.toThrow(/does not support permissionMode/i);
  });
});
