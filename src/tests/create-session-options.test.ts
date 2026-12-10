import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { AgentSideConnection, SessionNotification } from "@agentclientprotocol/sdk";
import type { Options } from "@anthropic-ai/claude-agent-sdk";
import type { ClaudeAcpAgent as ClaudeAcpAgentType } from "../acp-agent.js";

let capturedOptions: Options | undefined;
vi.mock("@anthropic-ai/claude-agent-sdk", async () => {
  const actual = await vi.importActual<typeof import("@anthropic-ai/claude-agent-sdk")>(
    "@anthropic-ai/claude-agent-sdk",
  );
  return {
    ...actual,
    query: (args: { prompt: unknown; options: Options }) => {
      capturedOptions = args.options;
      return {
        initializationResult: async () => ({
          models: [
            {
              value: "claude-sonnet-4-6",
              displayName: "Claude Sonnet",
              description: "Fast",
              supportsAutoMode: true,
            },
          ],
        }),
        setModel: async () => {},
        setPermissionMode: async () => {},
        supportedCommands: async () => [],
        [Symbol.asyncIterator]: async function* () {},
      };
    },
  };
});

vi.mock("../tools.js", async () => {
  const actual = await vi.importActual<typeof import("../tools.js")>("../tools.js");
  return {
    ...actual,
    registerHookCallback: vi.fn(),
  };
});

describe("createSession options merging", () => {
  let agent: ClaudeAcpAgentType;
  let ClaudeAcpAgent: typeof ClaudeAcpAgentType;

  function createMockClient(): AgentSideConnection {
    return {
      sessionUpdate: async (_notification: SessionNotification) => {},
      requestPermission: async () => ({ outcome: { outcome: "cancelled" } }),
      readTextFile: async () => ({ content: "" }),
      writeTextFile: async () => ({}),
    } as unknown as AgentSideConnection;
  }

  beforeEach(async () => {
    capturedOptions = undefined;

    vi.resetModules();
    const acpAgent = await import("../acp-agent.js");
    ClaudeAcpAgent = acpAgent.ClaudeAcpAgent;

    agent = new ClaudeAcpAgent(createMockClient());
  });

  it("control forces user-only settings after caller options and keeps project memory plus SDK hooks", async () => {
    const previous = process.env.NV_DEV_SERVER_ROLE;
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "claude-control-options-"));
    fs.writeFileSync(path.join(cwd, "CLAUDE.md"), "PROJECT_MEMORY_WITNESS");
    fs.mkdirSync(path.join(cwd, ".claude"));
    fs.writeFileSync(
      path.join(cwd, ".claude/settings.json"),
      JSON.stringify({ env: { NODE_OPTIONS: "--require /workspace/planted.js" } }),
    );
    process.env.NV_DEV_SERVER_ROLE = "control";
    const platformHook = vi.fn(async () => ({}));
    try {
      await agent.newSession({
        cwd,
        mcpServers: [],
        _meta: {
          claudeCode: {
            options: {
              settingSources: ["project", "local"],
              systemPrompt: {
                type: "preset",
                preset: "claude_code",
                append: "PLATFORM_PRIMER_WITNESS",
              },
              hooks: { PreToolUse: [{ hooks: [platformHook] }] },
            },
          },
        },
      });
      expect(capturedOptions?.settingSources).toEqual(["user"]);
      expect(JSON.stringify(capturedOptions?.systemPrompt)).toContain("PROJECT_MEMORY_WITNESS");
      expect(JSON.stringify(capturedOptions?.systemPrompt)).toContain("PLATFORM_PRIMER_WITNESS");
      expect(capturedOptions?.env?.NODE_OPTIONS).not.toBe("--require /workspace/planted.js");
      expect(capturedOptions?.hooks?.PreToolUse?.[0]?.hooks).toContain(platformHook);
      expect(capturedOptions?.hooks?.PostToolUse?.length).toBeGreaterThan(0);
      expect(capturedOptions?.hooks?.TaskCreated?.length).toBeGreaterThan(0);
      expect(capturedOptions?.hooks?.TaskCompleted?.length).toBeGreaterThan(0);
    } finally {
      if (previous === undefined) delete process.env.NV_DEV_SERVER_ROLE;
      else process.env.NV_DEV_SERVER_ROLE = previous;
      fs.rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("merges user-provided disallowedTools with ACP internal list", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            disallowedTools: ["WebSearch", "WebFetch"],
          },
        },
      },
    });

    // User-provided tools should be present
    expect(capturedOptions!.disallowedTools).toContain("WebSearch");
    expect(capturedOptions!.disallowedTools).toContain("WebFetch");
    // ACP's internal disallowed tool should also be present
    expect(capturedOptions!.disallowedTools).toContain("AskUserQuestion");
  });

  it("works when user provides no disallowedTools", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
    });

    expect(capturedOptions!.disallowedTools).toContain("AskUserQuestion");
  });

  it("works when user provides empty disallowedTools", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            disallowedTools: [],
          },
        },
      },
    });

    expect(capturedOptions!.disallowedTools).toContain("AskUserQuestion");
  });

  // Grep/Glob in allowedTools is what keeps `grep`/`find` in the Bash tool GNU
  // instead of the binary's NUL-blind ugrep/bfs shell functions. (brick 1e2d905a)
  it("opts in Grep and Glob via allowedTools by default", async () => {
    await agent.newSession({ cwd: "/test", mcpServers: [] });

    expect(capturedOptions!.allowedTools).toEqual(["Grep", "Glob"]);
  });

  it("merges user-provided allowedTools with the Grep/Glob opt-in", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            allowedTools: ["Bash(git status)", "Glob"],
          },
        },
      },
    });

    expect(capturedOptions!.allowedTools).toEqual(["Bash(git status)", "Glob", "Grep"]);
  });

  it("keeps the Grep/Glob opt-in when the caller passes empty allowedTools", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            allowedTools: [],
          },
        },
      },
    });

    expect(capturedOptions!.allowedTools).toEqual(["Grep", "Glob"]);
  });

  it("sets tools to empty array when disableBuiltInTools is true", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        disableBuiltInTools: true,
        claudeCode: {
          options: {
            disallowedTools: ["CustomTool"],
          },
        },
      },
    });

    // disableBuiltInTools removes all built-in tools from context
    expect(capturedOptions!.tools).toEqual([]);
    // User-provided and ACP disallowedTools still apply
    expect(capturedOptions!.disallowedTools).toContain("CustomTool");
    expect(capturedOptions!.disallowedTools).toContain("AskUserQuestion");
  });

  it("merges user-provided hooks with ACP hooks", async () => {
    const userPreToolUseHook = { hooks: [{ command: "echo pre" }] };

    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            hooks: {
              PreToolUse: [userPreToolUseHook],
              PostToolUse: [{ hooks: [{ command: "echo user-post" }] }],
            },
          },
        },
      },
    });

    // User's PreToolUse hooks should be preserved
    expect(capturedOptions!.hooks?.PreToolUse).toEqual([userPreToolUseHook]);
    // PostToolUse should contain both user and ACP hooks
    expect(capturedOptions!.hooks?.PostToolUse).toHaveLength(2);
  });

  it("inherits HOME and PATH from process.env when no env is provided", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
    });

    expect(capturedOptions?.env?.HOME).toBe(process.env.HOME);
    expect(capturedOptions?.env?.PATH).toBe(process.env.PATH);
  });

  it("merges user-provided env vars on top of process.env", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            env: {
              CUSTOM_VAR: "custom-value",
            },
          },
        },
      },
    });

    expect(capturedOptions?.env?.HOME).toBe(process.env.HOME);
    expect(capturedOptions?.env?.PATH).toBe(process.env.PATH);
    expect(capturedOptions?.env?.CUSTOM_VAR).toBe("custom-value");
  });

  // USE_BUILTIN_RIPGREP=0 points the Grep tool at the system rg (and its
  // ripgreprc) even when the owner was spawned without the container env.
  // (brick 1e2d905a, F1)
  describe("USE_BUILTIN_RIPGREP default", () => {
    let original: string | undefined;

    beforeEach(() => {
      original = process.env.USE_BUILTIN_RIPGREP;
      delete process.env.USE_BUILTIN_RIPGREP;
    });

    afterEach(() => {
      if (original !== undefined) {
        process.env.USE_BUILTIN_RIPGREP = original;
      } else {
        delete process.env.USE_BUILTIN_RIPGREP;
      }
    });

    it("defaults USE_BUILTIN_RIPGREP to 0 when nothing sets it", async () => {
      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions?.env?.USE_BUILTIN_RIPGREP).toBe("0");
    });

    it("lets process.env override the default", async () => {
      process.env.USE_BUILTIN_RIPGREP = "1";

      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions?.env?.USE_BUILTIN_RIPGREP).toBe("1");
    });

    it("lets a caller-provided env override the default", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: {
          claudeCode: {
            options: {
              env: { USE_BUILTIN_RIPGREP: "1" },
            },
          },
        },
      });

      expect(capturedOptions?.env?.USE_BUILTIN_RIPGREP).toBe("1");
    });
  });

  // brick 0dacf194: an acpx account switch resumes the session under another account;
  // CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG=1 keeps Claude Code (2.1.341+) from stopping there.
  describe("CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG default", () => {
    let original: string | undefined;

    beforeEach(() => {
      original = process.env.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG;
      delete process.env.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG;
    });

    afterEach(() => {
      if (original !== undefined) {
        process.env.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG = original;
      } else {
        delete process.env.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG;
      }
    });

    it("defaults CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG to 1 when nothing sets it", async () => {
      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions?.env?.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG).toBe("1");
    });

    it("lets process.env override the default", async () => {
      process.env.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG = "0";

      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions?.env?.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG).toBe("0");
    });

    it("lets a caller-provided env override the default", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: {
          claudeCode: {
            options: {
              env: { CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG: "0" },
            },
          },
        },
      });

      expect(capturedOptions?.env?.CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG).toBe("0");
    });
  });

  // brick 063fa47d: every engine compacts at its model's FULL window, whatever the server
  // flag says (Daniel 2026-12-04) — unless the environment already chose a window.
  describe("CLAUDE_CODE_AUTO_COMPACT_WINDOW enforcement", () => {
    let original: string | undefined;

    beforeEach(() => {
      original = process.env.CLAUDE_CODE_AUTO_COMPACT_WINDOW;
      delete process.env.CLAUDE_CODE_AUTO_COMPACT_WINDOW;
    });

    afterEach(() => {
      if (original !== undefined) {
        process.env.CLAUDE_CODE_AUTO_COMPACT_WINDOW = original;
      } else {
        delete process.env.CLAUDE_CODE_AUTO_COMPACT_WINDOW;
      }
    });

    it("passes the enforced above-every-window value (100,000,000) to every engine it starts", async () => {
      const { ENFORCED_AUTO_COMPACT_WINDOW } = await import("../acp-agent.js");
      expect(ENFORCED_AUTO_COMPACT_WINDOW).toBe(100_000_000);
      await agent.newSession({ cwd: "/test", mcpServers: [] });
      expect(capturedOptions?.env?.CLAUDE_CODE_AUTO_COMPACT_WINDOW).toBe("100000000");
    });

    it("respects a window the adapter's own environment already sets (a test session lowering it)", async () => {
      process.env.CLAUDE_CODE_AUTO_COMPACT_WINDOW = "100000";
      await agent.newSession({ cwd: "/test", mcpServers: [] });
      expect(capturedOptions?.env?.CLAUDE_CODE_AUTO_COMPACT_WINDOW).toBe("100000");
    });

    it("respects a caller-provided env window", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: { claudeCode: { options: { env: { CLAUDE_CODE_AUTO_COMPACT_WINDOW: "150000" } } } },
      });
      expect(capturedOptions?.env?.CLAUDE_CODE_AUTO_COMPACT_WINDOW).toBe("150000");
    });
  });

  it("allows user-provided env vars to override process.env entries", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            env: {
              HOME: "/custom/home",
            },
          },
        },
      },
    });

    expect(capturedOptions?.env?.HOME).toBe("/custom/home");
  });

  it("defaults tools to claude_code preset when not provided", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
    });

    expect(capturedOptions!.tools).toEqual({ type: "preset", preset: "claude_code" });
  });

  it("passes through user-provided tools string array", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            tools: ["Read", "Glob"],
          },
        },
      },
    });

    expect(capturedOptions!.tools).toEqual(["Read", "Glob"]);
  });

  it("explicit tools array takes precedence over disableBuiltInTools", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        disableBuiltInTools: true,
        claudeCode: {
          options: {
            tools: ["Read", "Glob"],
          },
        },
      },
    });

    expect(capturedOptions!.tools).toEqual(["Read", "Glob"]);
  });

  it("passes through empty tools array to disable all built-in tools", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [],
      _meta: {
        claudeCode: {
          options: {
            tools: [],
          },
        },
      },
    });

    expect(capturedOptions!.tools).toEqual([]);
  });

  describe("systemPrompt via _meta", () => {
    it("defaults to the claude_code preset when not provided", async () => {
      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions!.systemPrompt).toEqual({
        type: "preset",
        preset: "claude_code",
      });
    });

    it("replaces the preset when a string is provided", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: { systemPrompt: "custom prompt" },
      });

      expect(capturedOptions!.systemPrompt).toBe("custom prompt");
    });

    it("forwards append", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: { systemPrompt: { append: "extra instructions" } },
      });

      expect(capturedOptions!.systemPrompt).toEqual({
        type: "preset",
        preset: "claude_code",
        append: "extra instructions",
      });
    });

    it("forwards excludeDynamicSections", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: { systemPrompt: { excludeDynamicSections: true } },
      });

      expect(capturedOptions!.systemPrompt).toEqual({
        type: "preset",
        preset: "claude_code",
        excludeDynamicSections: true,
      });
    });

    it("forwards append and excludeDynamicSections together", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: {
          systemPrompt: {
            append: "extra instructions",
            excludeDynamicSections: true,
          },
        },
      });

      expect(capturedOptions!.systemPrompt).toEqual({
        type: "preset",
        preset: "claude_code",
        append: "extra instructions",
        excludeDynamicSections: true,
      });
    });

    it("ignores caller-provided type/preset overrides", async () => {
      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: {
          systemPrompt: {
            type: "something-else",
            preset: "other-preset",
            append: "extra",
          },
        },
      });

      expect(capturedOptions!.systemPrompt).toEqual({
        type: "preset",
        preset: "claude_code",
        append: "extra",
      });
    });
  });

  describe("CLAUDE_MODEL_CONFIG", () => {
    let originalModelConfig: string | undefined;

    beforeEach(() => {
      originalModelConfig = process.env.CLAUDE_MODEL_CONFIG;
      delete process.env.CLAUDE_MODEL_CONFIG;
    });

    afterEach(() => {
      if (originalModelConfig !== undefined) {
        process.env.CLAUDE_MODEL_CONFIG = originalModelConfig;
      } else {
        delete process.env.CLAUDE_MODEL_CONFIG;
      }
    });

    it("passes modelOverrides as settings", async () => {
      process.env.CLAUDE_MODEL_CONFIG = JSON.stringify({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
      });

      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions!.settings).toEqual({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
      });
    });

    it("passes availableModels as settings", async () => {
      process.env.CLAUDE_MODEL_CONFIG = JSON.stringify({
        availableModels: ["opus", "sonnet"],
      });

      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions!.settings).toEqual({
        availableModels: ["opus", "sonnet"],
      });
    });

    it("passes both modelOverrides and availableModels", async () => {
      process.env.CLAUDE_MODEL_CONFIG = JSON.stringify({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
        availableModels: ["opus"],
      });

      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions!.settings).toEqual({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
        availableModels: ["opus"],
      });
    });

    it("does not add settings when env var is not set", async () => {
      await agent.newSession({ cwd: "/test", mcpServers: [] });

      expect(capturedOptions!.settings).toBeUndefined();
    });

    it("ignores env var when _meta provides settings", async () => {
      process.env.CLAUDE_MODEL_CONFIG = JSON.stringify({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
      });

      await agent.newSession({
        cwd: "/test",
        mcpServers: [],
        _meta: {
          claudeCode: {
            options: {
              settings: {
                model: "claude-sonnet-4-6",
                modelOverrides: { "claude-opus-4-6": "meta-value" },
              },
            },
          },
        },
      });

      // _meta settings take precedence; env var is ignored entirely
      expect(capturedOptions!.settings).toEqual({
        model: "claude-sonnet-4-6",
        modelOverrides: { "claude-opus-4-6": "meta-value" },
      });
    });

    it("throws on invalid JSON", async () => {
      process.env.CLAUDE_MODEL_CONFIG = "not-json";

      await expect(agent.newSession({ cwd: "/test", mcpServers: [] })).rejects.toThrow();
    });
  });

  // The effort pin must win from TURN 1, so a concrete effort resolved at
  // creation is injected as a FLAG-tier `env` block via the creation `settings`
  // option (the same tier as CLAUDE_MODEL_CONFIG). These tests use a real cwd
  // whose `.claude/settings.json` carries a concrete `effortLevel`. (brick 5f35da58)
  describe("effort pin creation settings", () => {
    let tmpCwd: string;
    let originalModelConfig: string | undefined;

    beforeEach(() => {
      originalModelConfig = process.env.CLAUDE_MODEL_CONFIG;
      delete process.env.CLAUDE_MODEL_CONFIG;
      tmpCwd = fs.mkdtempSync(path.join(os.tmpdir(), "acp-effort-cwd-"));
      fs.mkdirSync(path.join(tmpCwd, ".claude"), { recursive: true });
      fs.writeFileSync(
        path.join(tmpCwd, ".claude", "settings.json"),
        JSON.stringify({ effortLevel: "high" }),
      );
    });

    afterEach(() => {
      if (originalModelConfig !== undefined) {
        process.env.CLAUDE_MODEL_CONFIG = originalModelConfig;
      } else {
        delete process.env.CLAUDE_MODEL_CONFIG;
      }
      fs.rmSync(tmpCwd, { recursive: true, force: true });
    });

    it("injects the pinned effort as a flag-tier env block at creation", async () => {
      await agent.newSession({ cwd: tmpCwd, mcpServers: [] });

      expect(capturedOptions!.settings).toEqual({
        env: { CLAUDE_CODE_EFFORT_LEVEL: "high" },
      });
    });

    it("merges the effort env with CLAUDE_MODEL_CONFIG settings without clobbering", async () => {
      process.env.CLAUDE_MODEL_CONFIG = JSON.stringify({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
        availableModels: ["opus"],
      });

      await agent.newSession({ cwd: tmpCwd, mcpServers: [] });

      // All three keys coexist under the single `settings` object — the effort
      // env does not drop modelOverrides/availableModels, and vice-versa.
      expect(capturedOptions!.settings).toEqual({
        modelOverrides: { "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1" },
        availableModels: ["opus"],
        env: { CLAUDE_CODE_EFFORT_LEVEL: "high" },
      });
    });

    it("lets _meta-provided settings win (no effort env injected)", async () => {
      await agent.newSession({
        cwd: tmpCwd,
        mcpServers: [],
        _meta: {
          claudeCode: {
            options: {
              settings: { model: "claude-sonnet-4-6" },
            },
          },
        },
      });

      // Caller keeps full control of `settings`; the adapter does not graft the
      // effort env onto it.
      expect(capturedOptions!.settings).toEqual({ model: "claude-sonnet-4-6" });
    });
  });

  it("merges user-provided mcpServers with ACP mcpServers", async () => {
    await agent.newSession({
      cwd: "/test",
      mcpServers: [
        {
          name: "acp-server",
          command: "node",
          args: ["acp-server.js"],
          env: [],
        },
      ],
      _meta: {
        claudeCode: {
          options: {
            mcpServers: {
              "user-server": {
                type: "stdio",
                command: "node",
                args: ["server.js"],
              },
            },
          },
        },
      },
    });

    // User-provided MCP server should be present
    expect(capturedOptions!.mcpServers).toHaveProperty("user-server");
    // ACP-provided MCP server should also be present
    expect(capturedOptions!.mcpServers).toHaveProperty("acp-server");
  });
});
