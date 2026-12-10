import { describe, it, expect, beforeAll, beforeEach, afterEach, vi } from "vitest";
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import type { AgentSideConnection } from "@agentclientprotocol/sdk";
import type { ClaudeAcpAgent as ClaudeAcpAgentType } from "../acp-agent.js";

const { querySpy } = vi.hoisted(() => ({
  querySpy: vi.fn(),
}));

vi.mock("@anthropic-ai/claude-agent-sdk", async () => {
  const actual = await vi.importActual<any>("@anthropic-ai/claude-agent-sdk");
  return {
    ...actual,
    query: querySpy,
  };
});

describe("ClaudeAcpAgent settings", () => {
  let tempDir: string;
  let originalClaudeConfigDir: string | undefined;

  function createMockClient(): AgentSideConnection {
    return {
      sessionUpdate: async () => {},
      requestPermission: async () => ({ outcome: { outcome: "cancelled" } }),
      readTextFile: async () => ({ content: "" }),
      writeTextFile: async () => ({}),
    } as unknown as AgentSideConnection;
  }

  function mockQuery() {
    let capturedOptions: any;
    const setModelSpy = vi.fn();
    querySpy.mockImplementation(({ options }: any) => {
      capturedOptions = options;
      return {
        initializationResult: async () => ({
          models: [
            {
              value: "claude-sonnet-4-6",
              displayName: "Claude Sonnet 4.5",
              description: "Default",
            },
          ],
        }),
        setModel: setModelSpy,
        supportedCommands: async () => [],
      } as any;
    });
    return { getCapturedOptions: () => capturedOptions, setModelSpy };
  }

  // The first import of acp-agent.js (plus the real SDK via importActual) is a cold
  // transform+load that took 4.3–5.5 s on a loaded devbox workbench, past vitest's 5 s
  // default, and timed out whichever test ran first (brick 0dacf194). Pay it once here,
  // under a generous timeout; each test's import after vi.resetModules() is then warm.
  beforeAll(async () => {
    await import("../acp-agent.js");
  }, 60_000);

  beforeEach(async () => {
    tempDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), "acp-agent-settings-"));
    originalClaudeConfigDir = process.env.CLAUDE_CONFIG_DIR;
    process.env.CLAUDE_CONFIG_DIR = tempDir;
    querySpy.mockReset();
    vi.resetModules();
  });

  afterEach(async () => {
    if (originalClaudeConfigDir) {
      process.env.CLAUDE_CONFIG_DIR = originalClaudeConfigDir;
    } else {
      delete process.env.CLAUDE_CONFIG_DIR;
    }
    await fs.promises.rm(tempDir, { recursive: true, force: true });
  });

  it("uses permissions.defaultMode for new sessions", async () => {
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({
        permissions: {
          defaultMode: "dontAsk",
        },
      }),
    );

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const { getCapturedOptions } = mockQuery();

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    expect(getCapturedOptions().permissionMode).toBe("dontAsk");
    expect(getCapturedOptions().settingSources).toEqual(["user", "project", "local"]);
    expect(response.modes.currentModeId).toBe("dontAsk");
  });

  it("supports acceptEdits mode defaults", async () => {
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({
        permissions: {
          defaultMode: "acceptEdits",
        },
      }),
    );

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const { getCapturedOptions } = mockQuery();

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    expect(getCapturedOptions().permissionMode).toBe("acceptEdits");
    expect(response.modes.currentModeId).toBe("acceptEdits");
  });

  it("drops escalating defaultMode when it comes from project-tier settings", async () => {
    // bypassPermissions in .claude/settings.json (a repo-committed tier) is
    // filtered by the SDK's trust policy and clamps to 'default'.
    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(path.join(projectDir, ".claude"), { recursive: true });
    await fs.promises.writeFile(
      path.join(projectDir, ".claude", "settings.json"),
      JSON.stringify({ permissions: { defaultMode: "bypassPermissions" } }),
    );

    const { getCapturedOptions } = mockQuery();

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    expect(getCapturedOptions().permissionMode).toBe("default");
    expect(response.modes.currentModeId).toBe("default");
  });

  it("defaults to 'default' when no permissions.defaultMode is set", async () => {
    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const { getCapturedOptions } = mockQuery();

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    expect(getCapturedOptions().permissionMode).toBe("default");
    expect(response.modes.currentModeId).toBe("default");
  });

  it("falls back to 'default' when permissions.defaultMode is invalid", async () => {
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({
        permissions: {
          defaultMode: "not-a-real-mode",
        },
      }),
    );

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const { getCapturedOptions } = mockQuery();

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    // Bad mode is ignored at the usage site; session creation must not throw.
    expect(getCapturedOptions().permissionMode).toBe("default");
    expect(response.modes.currentModeId).toBe("default");
  });

  it("ignores model from settings when it is not a string", async () => {
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({
        model: 123,
      }),
    );

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const { setModelSpy } = mockQuery();

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    // Bad model is ignored at the usage site; falls back to the first SDK model.
    // No concrete override resolved (resolvedFromInput === undefined), so the
    // box-default path ACTIVELY resets the SDK to its own default via
    // setModel(undefined) — a no-op on session/new, but on session/resume it
    // clears a replayed `/model <x>` pin so the live model matches the advertised
    // default (W13-24-11 R2). The advertised id is unchanged (models[0]).
    expect(setModelSpy).toHaveBeenCalledTimes(1);
    expect(setModelSpy).toHaveBeenCalledWith(undefined);
    expect(response.models.currentModelId).toBe("claude-sonnet-4-6");
  });

  describe("auto mode availability per model", () => {
    function mockQueryWithModels(models: any[]): {
      getCapturedOptions: () => any;
      setModelSpy: ReturnType<typeof vi.fn>;
      setPermissionModeSpy: ReturnType<typeof vi.fn>;
    } {
      let capturedOptions: any;
      const setModelSpy = vi.fn();
      const setPermissionModeSpy = vi.fn();
      querySpy.mockImplementation(({ options }: any) => {
        capturedOptions = options;
        return {
          initializationResult: async () => ({ models }),
          setModel: setModelSpy,
          setPermissionMode: setPermissionModeSpy,
          supportedCommands: async () => [],
        } as any;
      });
      return {
        getCapturedOptions: () => capturedOptions,
        setModelSpy,
        setPermissionModeSpy,
      };
    }

    it("omits `auto` from availableModes when the resolved model lacks supportsAutoMode", async () => {
      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      mockQueryWithModels([
        {
          value: "claude-haiku-4-5",
          displayName: "Claude Haiku",
          description: "Fast",
          // supportsAutoMode intentionally omitted
        },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modeIds: string[] = response.modes.availableModes.map((m: any) => m.id);
      expect(modeIds).not.toContain("auto");
      expect(modeIds).toEqual(
        expect.arrayContaining(["default", "acceptEdits", "plan", "dontAsk"]),
      );
    });

    it("includes `auto` when the resolved model has supportsAutoMode: true", async () => {
      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      mockQueryWithModels([
        {
          value: "claude-opus-4-5",
          displayName: "Claude Opus",
          description: "Most capable",
          supportsAutoMode: true,
        },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modeIds: string[] = response.modes.availableModes.map((m: any) => m.id);
      expect(modeIds).toContain("auto");
    });

    it("clamps permissions.defaultMode='auto' to 'default' on a model that lacks supportsAutoMode", async () => {
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({ permissions: { defaultMode: "auto" } }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      const { getCapturedOptions, setPermissionModeSpy } = mockQueryWithModels([
        {
          value: "claude-haiku-4-5",
          displayName: "Claude Haiku",
          description: "Fast",
          // supportsAutoMode intentionally omitted
        },
      ]);

      const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

      try {
        const { ClaudeAcpAgent } = await import("../acp-agent.js");
        const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

        const response = await (agent as any).createSession({
          cwd: projectDir,
          mcpServers: [],
          _meta: { disableBuiltInTools: true },
        });

        // Options.permissionMode is built before init resolves, so it still
        // carries the user-typed value; the SDK was synced via
        // setPermissionMode after we discovered the model can't honor it.
        expect(getCapturedOptions().permissionMode).toBe("auto");
        expect(setPermissionModeSpy).toHaveBeenCalledWith("default");
        expect(response.modes.currentModeId).toBe("default");
        expect(response.modes.availableModes.map((m: any) => m.id)).not.toContain("auto");

        // A descriptive warning was logged so operators see the clamp.
        const messages = errorSpy.mock.calls.map((c) => c.join(" "));
        expect(messages.some((m) => m.includes("auto") && m.includes("claude-haiku-4-5"))).toBe(
          true,
        );
      } finally {
        errorSpy.mockRestore();
      }
    });

    it("does not clamp permissions.defaultMode='auto' on a model that supports auto", async () => {
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({ permissions: { defaultMode: "auto" } }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      const { getCapturedOptions, setPermissionModeSpy } = mockQueryWithModels([
        {
          value: "claude-opus-4-5",
          displayName: "Claude Opus",
          description: "Most capable",
          supportsAutoMode: true,
        },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      expect(getCapturedOptions().permissionMode).toBe("auto");
      expect(setPermissionModeSpy).not.toHaveBeenCalled();
      expect(response.modes.currentModeId).toBe("auto");
    });
  });

  describe("availableModels allowlist from settings", () => {
    function mockQueryWithModels(models: any[]): {
      setModelSpy: ReturnType<typeof vi.fn>;
    } {
      const setModelSpy = vi.fn();
      querySpy.mockImplementation(() => {
        return {
          initializationResult: async () => ({ models }),
          setModel: setModelSpy,
          supportedCommands: async () => [],
        } as any;
      });
      return { setModelSpy };
    }

    it("restricts configOptions to the user's allowlist using their exact IDs", async () => {
      // Reproduces the scenario from
      // https://github.com/agentclientprotocol/claude-agent-acp/issues/620:
      // user lists `claude-haiku-4-5` (no date pin) in availableModels, but
      // the SDK still surfaces its `haiku` alias which resolves to a
      // date-pinned variant the user doesn't have access to.
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({
          availableModels: [
            "claude-sonnet-4-6[1m]",
            "claude-opus-4-6[1m]",
            "claude-haiku-4-5",
            "claude-opus-4-7[1m]",
          ],
        }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        {
          value: "sonnet[1m]",
          displayName: "Sonnet (1M context)",
          description: "Sonnet 4.6 long context",
        },
        {
          value: "opus[1m]",
          displayName: "Opus (1M context)",
          description: "Opus 1M context",
        },
        { value: "haiku", displayName: "Haiku", description: "Fast" },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modelOption = response.configOptions.find((o: any) => o.id === "model");
      // `fable` is always appended additively (see `injectFableModel`): the
      // SDK never surfaces it, so the adapter injects it on every init.
      expect(modelOption.options.map((o: any) => o.value)).toEqual([
        "default",
        "claude-sonnet-4-6[1m]",
        "claude-opus-4-6[1m]",
        "claude-haiku-4-5",
        "claude-opus-4-7[1m]",
        "fable",
        "opus",
      ]);
    });

    it("unions availableModels across user and project settings", async () => {
      // https://code.claude.com/docs/en/model-config#merge-behavior
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({ availableModels: ["claude-haiku-4-5"] }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(path.join(projectDir, ".claude"), { recursive: true });
      await fs.promises.writeFile(
        path.join(projectDir, ".claude", "settings.json"),
        JSON.stringify({
          availableModels: ["claude-haiku-4-5", "claude-opus-4-7[1m]"],
        }),
      );

      mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        { value: "haiku", displayName: "Haiku", description: "Fast" },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modelOption = response.configOptions.find((o: any) => o.id === "model");
      // User and project entries are unioned and deduplicated; `fable` is then
      // appended additively (see `injectFableModel`).
      expect(modelOption.options.map((o: any) => o.value)).toEqual([
        "default",
        "claude-haiku-4-5",
        "claude-opus-4-7[1m]",
        "fable",
        "opus",
      ]);
    });

    it("returns only the default entry when availableModels is an empty array", async () => {
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({ availableModels: [] }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        { value: "haiku", displayName: "Haiku", description: "Fast" },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modelOption = response.configOptions.find((o: any) => o.id === "model");
      // Empty allowlist keeps only Default; `fable` is still appended additively
      // (the injection is independent of the allowlist — see `injectFableModel`).
      expect(modelOption.options.map((o: any) => o.value)).toEqual(["default", "fable", "opus"]);
    });

    it("does not filter when availableModels is absent from settings", async () => {
      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        { value: "haiku", displayName: "Haiku", description: "Fast" },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modelOption = response.configOptions.find((o: any) => o.id === "model");
      // No allowlist → SDK list passes through unchanged, then `fable` is
      // appended additively (see `injectFableModel`).
      expect(modelOption.options.map((o: any) => o.value)).toEqual([
        "default",
        "haiku",
        "fable",
        "opus",
      ]);
    });

    it("advertises fable additively and idempotently on every init", async () => {
      // The bundled Claude Code binary can RUN fable but never advertises it
      // (server-side launch gate), so the adapter injects it unconditionally.
      // This guards the additive + idempotent contract and the resume-stability
      // it underwrites: because `fable` is re-asserted on every `createSession`
      // (new AND resume), its advertised id never drifts to `claude-fable-5`.
      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      // SDK list already containing a `fable` entry must NOT be duplicated.
      mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        { value: "sonnet", displayName: "Sonnet", description: "Sonnet" },
        { value: "haiku", displayName: "Haiku", description: "Fast" },
        { value: "fable", displayName: "Fable", description: "Fable" },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modelOption = response.configOptions.find((o: any) => o.id === "model");
      const values = modelOption.options.map((o: any) => o.value);
      // Base set preserved, fable present exactly once (idempotent).
      expect(values).toEqual(["default", "sonnet", "haiku", "fable", "opus"]);
      expect(values.filter((v: string) => v === "fable")).toHaveLength(1);
      // Advertised via the top-level session model state too.
      expect(response.models.availableModels.map((m: any) => m.modelId)).toContain("fable");
    });

    it("passes the user's exact ID to setModel when it matches an SDK alias", async () => {
      // Without the allowlist, the SDK would resolve `haiku` to a
      // date-pinned variant. Forcing setModel to receive `claude-haiku-4-5`
      // is exactly what the issue's workaround
      // (`ANTHROPIC_DEFAULT_HAIKU_MODEL`) achieves manually.
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({
          availableModels: ["claude-haiku-4-5"],
          model: "claude-haiku-4-5",
        }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      const { setModelSpy } = mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        { value: "haiku", displayName: "Haiku", description: "Fast" },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      expect(setModelSpy).toHaveBeenCalledWith("claude-haiku-4-5");
      expect(response.models.currentModelId).toBe("claude-haiku-4-5");
    });

    it("does not inherit display info across mismatched model family versions", async () => {
      // https://github.com/agentclientprotocol/claude-agent-acp/issues/639:
      // when the SDK's `opus` alias resolves to Opus 4.7, an allowlist entry
      // of `claude-opus-4-6` (or `claude-opus-4-6[1m]`) used to substring-match
      // `opus` and inherit the "Opus 4.7" display info. With version-aware
      // matching, these entries fall back to showing their literal ID rather
      // than a misleading newer name.
      await fs.promises.writeFile(
        path.join(tempDir, "settings.json"),
        JSON.stringify({
          availableModels: [
            "claude-opus-4-6",
            "claude-opus-4-6[1m]",
            "claude-opus-4-7",
            "claude-opus-4-7[1m]",
          ],
        }),
      );

      const projectDir = path.join(tempDir, "project");
      await fs.promises.mkdir(projectDir, { recursive: true });

      mockQueryWithModels([
        { value: "default", displayName: "Default", description: "Default model" },
        {
          value: "opus",
          displayName: "Opus 4.7",
          description: "Claude Opus 4.7 — complex tasks, higher cost",
        },
        {
          value: "opus[1m]",
          displayName: "Opus 4.7 (1M context)",
          description: "Opus 4.7 with 1M context",
        },
      ]);

      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      const modelOption = response.configOptions.find((o: any) => o.id === "model");
      const byValue: Record<string, { name: string; description?: string }> = {};
      for (const opt of modelOption.options) {
        byValue[opt.value] = { name: opt.name, description: opt.description };
      }

      // 4-6 entries must NOT inherit the 4.7 SDK alias display info.
      expect(byValue["claude-opus-4-6"].name).toBe("claude-opus-4-6");
      expect(byValue["claude-opus-4-6"].description).toBe("");
      expect(byValue["claude-opus-4-6[1m]"].name).toBe("claude-opus-4-6[1m]");
      expect(byValue["claude-opus-4-6[1m]"].description).toBe("");

      // 4-7 entries continue to inherit display info from a 4.7 SDK alias.
      expect(byValue["claude-opus-4-7"].name).toBe("Opus 4.7");
      expect(byValue["claude-opus-4-7[1m]"].name).toMatch(/Opus 4\.7/);
    });
  });

  it("resolves model aliases like opus[1m] and advertises them under the configured alias", async () => {
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({
        model: "opus[1m]",
      }),
    );

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const setModelSpy = vi.fn();
    // This SDK model list is "resume-shaped": it surfaces only resolved
    // concrete ids (no "opus[1m]" alias entry), exactly as the SDK does when
    // an on-disk session has the model pinned. The user configured the alias
    // "opus[1m]".
    querySpy.mockImplementation(({ options: _options }: any) => {
      return {
        initializationResult: async () => ({
          models: [
            {
              value: "claude-opus-4-6",
              displayName: "Claude Opus 4.6",
              description: "Base",
            },
            {
              value: "claude-opus-4-6-1m",
              displayName: "Claude Opus 4.6 (1M)",
              description: "Long context",
            },
          ],
        }),
        setModel: setModelSpy,
        supportedCommands: async () => [],
      } as any;
    });

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    // The SDK is still driven to the resolved concrete id...
    expect(setModelSpy).toHaveBeenCalledWith("claude-opus-4-6-1m");
    // ...but what we ADVERTISE stays the configured alias, so a generic ACP
    // client that persisted "opus[1m]" can re-assert it across reconnects.
    expect(response.models.currentModelId).toBe("opus[1m]");
    const advertisedIds = response.models.availableModels.map((m: any) => m.modelId);
    expect(advertisedIds).toContain("opus[1m]");
    expect(advertisedIds).not.toContain("claude-opus-4-6-1m");
  });

  it("keeps the advertised opus[1m] id stable across session/new and session/resume (Bug B regression)", async () => {
    // Bug B: production acpx-ui pins the model as the alias "opus[1m]" and, on
    // every revival after turn 1, re-asserts that persisted alias against the
    // bridge's advertised model set using an exact-string match. On
    // session/new the SDK surfaces the alias verbatim; on session/resume the
    // on-disk session is pinned to the resolved concrete id, so the SDK
    // surfaces THAT instead. If the bridge let the advertised value drift to
    // the resolved id on resume, acpx's gate rejected the still-valid alias
    // and the session could no longer be revived. The bridge must therefore
    // advertise the SAME id ("opus[1m]") in both phases.
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({ model: "opus[1m]" }),
    );
    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const { ClaudeAcpAgent } = await import("../acp-agent.js");

    const advertisedFor = async (models: any[]): Promise<string[]> => {
      querySpy.mockImplementation(
        () =>
          ({
            initializationResult: async () => ({ models }),
            setModel: vi.fn(),
            supportedCommands: async () => [],
          }) as any,
      );
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());
      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });
      return response.models.availableModels.map((m: any) => m.modelId);
    };

    // session/new: the SDK surfaces the configured alias verbatim.
    const newAdvertised = await advertisedFor([
      { value: "default", displayName: "Default (recommended)", description: "" },
      { value: "sonnet", displayName: "Sonnet", description: "" },
      { value: "haiku", displayName: "Haiku", description: "" },
      { value: "opus[1m]", displayName: "Opus (1M context)", description: "" },
    ]);

    // session/resume: the on-disk session is pinned, so the SDK surfaces the
    // resolved concrete id in place of the alias.
    const resumeAdvertised = await advertisedFor([
      { value: "default", displayName: "Default (recommended)", description: "" },
      { value: "sonnet", displayName: "Sonnet", description: "" },
      { value: "sonnet[1m]", displayName: "Sonnet (1M context)", description: "" },
      { value: "haiku", displayName: "Haiku", description: "" },
      { value: "claude-opus-5[1m]", displayName: "Opus 5 (1M context)", description: "" },
    ]);

    // The opus model is advertised under the same stable alias in both phases,
    // and the volatile resolved id is never advertised.
    expect(newAdvertised).toContain("opus[1m]");
    expect(resumeAdvertised).toContain("opus[1m]");
    expect(resumeAdvertised).not.toContain("claude-opus-5[1m]");
  });

  it("skips the initial setModel when the resolved value matches the SDK's model list verbatim", async () => {
    // Covers the launcher case from PR #646: the launcher bakes the model into
    // ANTHROPIC_MODEL, the SDK already starts on that model, and a second
    // setModel call would be a redundant round-trip (and on some launcher
    // setups, more fragile than launch-time selection).
    const originalEnv = process.env.ANTHROPIC_MODEL;
    process.env.ANTHROPIC_MODEL = "claude-opus-4-6";

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const setModelSpy = vi.fn();
    querySpy.mockImplementation(() => {
      return {
        initializationResult: async () => ({
          models: [
            { value: "default", displayName: "Default", description: "" },
            { value: "claude-sonnet-4-6", displayName: "Claude Sonnet 4.6", description: "" },
            { value: "claude-opus-4-6", displayName: "Claude Opus 4.6", description: "" },
          ],
        }),
        setModel: setModelSpy,
        supportedCommands: async () => [],
      } as any;
    });

    try {
      const { ClaudeAcpAgent } = await import("../acp-agent.js");
      const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

      const response = await (agent as any).createSession({
        cwd: projectDir,
        mcpServers: [],
        _meta: { disableBuiltInTools: true },
      });

      expect(setModelSpy).not.toHaveBeenCalled();
      expect(response.models.currentModelId).toBe("claude-opus-4-6");
    } finally {
      if (originalEnv === undefined) {
        delete process.env.ANTHROPIC_MODEL;
      } else {
        process.env.ANTHROPIC_MODEL = originalEnv;
      }
    }
  });

  it("still calls setModel when the allowlist synthesizes a value the SDK has not surfaced", async () => {
    // The allowlist may rewrite a model's `value` to the user's literal ID
    // (e.g., `claude-haiku-4-5`) even when the SDK only exposed an alias
    // (`haiku`). In that case the SDK has not independently arrived at the
    // user's preferred ID, so we must sync via setModel.
    await fs.promises.writeFile(
      path.join(tempDir, "settings.json"),
      JSON.stringify({
        availableModels: ["claude-haiku-4-5"],
        model: "claude-haiku-4-5",
      }),
    );

    const projectDir = path.join(tempDir, "project");
    await fs.promises.mkdir(projectDir, { recursive: true });

    const setModelSpy = vi.fn();
    querySpy.mockImplementation(() => {
      return {
        initializationResult: async () => ({
          models: [
            { value: "default", displayName: "Default", description: "" },
            { value: "haiku", displayName: "Haiku", description: "Fast" },
          ],
        }),
        setModel: setModelSpy,
        supportedCommands: async () => [],
      } as any;
    });

    const { ClaudeAcpAgent } = await import("../acp-agent.js");
    const agent: ClaudeAcpAgentType = new ClaudeAcpAgent(createMockClient());

    const response = await (agent as any).createSession({
      cwd: projectDir,
      mcpServers: [],
      _meta: { disableBuiltInTools: true },
    });

    expect(setModelSpy).toHaveBeenCalledWith("claude-haiku-4-5");
    expect(response.models.currentModelId).toBe("claude-haiku-4-5");
  });
});
