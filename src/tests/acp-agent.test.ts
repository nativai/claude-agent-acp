import { describe, it, expect, beforeAll, beforeEach, afterAll, vi } from "vitest";
import { spawn, spawnSync } from "child_process";
import {
  Agent,
  AgentSideConnection,
  AvailableCommand,
  Client,
  ClientSideConnection,
  ndJsonStream,
  NewSessionResponse,
  ReadTextFileRequest,
  ReadTextFileResponse,
  RequestPermissionRequest,
  RequestPermissionResponse,
  SessionNotification,
  WriteTextFileRequest,
  WriteTextFileResponse,
} from "@agentclientprotocol/sdk";
import { nodeToWebWritable, nodeToWebReadable } from "../utils.js";
import {
  markdownEscape,
  toolInfoFromToolUse,
  toDisplayPath,
  toolUpdateFromToolResult,
  toolUpdateFromDiffToolResponse,
} from "../tools.js";
import {
  toAcpNotifications,
  promptToClaude,
  isLocalCommandMetadata,
  stripLocalCommandMetadata,
  ClaudeAcpAgent,
  claudeCliPath,
  describeAlwaysAllow,
  inferContextWindowFromModel,
  engineContextFromUsage,
  CONTEXT_COMPACTION_META_KEY,
  streamEventToAcpNotifications,
  RESUME_HEARTBEAT_MS,
  INIT_HARD_MS,
  WEDGE_DISPLAY_MS,
  SESSION_STATUS_NOTIFICATION,
  LAST_TURN_END_REASON_META_KEY,
  type SDKMessageFilter,
} from "../acp-agent.js";
import { Pushable } from "../utils.js";
import { deleteSession, query, SDKAssistantMessage } from "@anthropic-ai/claude-agent-sdk";
import { randomUUID } from "crypto";

vi.mock("@anthropic-ai/claude-agent-sdk", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@anthropic-ai/claude-agent-sdk")>();
  return {
    ...actual,
    deleteSession: vi.fn(),
  };
});
import type {
  BetaToolResultBlockParam,
  BetaToolSearchToolResultBlockParam,
  BetaWebSearchToolResultBlockParam,
  BetaWebFetchToolResultBlockParam,
  BetaCodeExecutionToolResultBlockParam,
} from "@anthropic-ai/sdk/resources/beta.mjs";

describe.skipIf(!process.env.RUN_INTEGRATION_TESTS)("ACP subprocess integration", () => {
  let child: ReturnType<typeof spawn>;

  beforeAll(async () => {
    const valid = spawnSync("tsc", { stdio: "inherit" });
    if (valid.status) {
      throw new Error("failed to compile");
    }
    // Start the subprocess
    child = spawn("npm", ["run", "--silent", "dev"], {
      stdio: ["pipe", "pipe", "inherit"],
      env: process.env,
    });
    child.on("error", (error) => {
      console.error("Error starting subprocess:", error);
    });
    child.on("exit", (exit) => {
      console.error("Exited with", exit);
    });
  });

  afterAll(() => {
    child.kill();
  });

  class TestClient implements Client {
    agent: Agent;
    files: Map<string, string> = new Map();
    receivedText: string = "";
    resolveAvailableCommands: (commands: AvailableCommand[]) => void;
    availableCommandsPromise: Promise<AvailableCommand[]>;

    constructor(agent: Agent) {
      this.agent = agent;
      this.resolveAvailableCommands = () => {};
      this.availableCommandsPromise = new Promise((resolve) => {
        this.resolveAvailableCommands = resolve;
      });
    }

    takeReceivedText() {
      const text = this.receivedText;
      this.receivedText = "";
      return text;
    }

    async requestPermission(params: RequestPermissionRequest): Promise<RequestPermissionResponse> {
      const optionId = params.options.find((p) => p.kind === "allow_once")!.optionId;

      return { outcome: { outcome: "selected", optionId } };
    }

    async sessionUpdate(params: SessionNotification): Promise<void> {
      console.error("RECEIVED", JSON.stringify(params, null, 4));

      switch (params.update.sessionUpdate) {
        case "agent_message_chunk": {
          if (params.update.content.type === "text") {
            this.receivedText += params.update.content.text;
          }
          break;
        }
        case "available_commands_update":
          this.resolveAvailableCommands(params.update.availableCommands);
          break;
        default:
          break;
      }
    }

    async writeTextFile(params: WriteTextFileRequest): Promise<WriteTextFileResponse> {
      this.files.set(params.path, params.content);
      return {};
    }

    async readTextFile(params: ReadTextFileRequest): Promise<ReadTextFileResponse> {
      const content = this.files.get(params.path) ?? "";
      return {
        content,
      };
    }
  }

  async function setupTestSession(cwd: string): Promise<{
    client: TestClient;
    connection: ClientSideConnection;
    newSessionResponse: NewSessionResponse;
  }> {
    let client;
    const input = nodeToWebWritable(child.stdin!);
    const output = nodeToWebReadable(child.stdout!);
    const stream = ndJsonStream(input, output);
    const connection = new ClientSideConnection((agent) => {
      client = new TestClient(agent);
      return client;
    }, stream);

    await connection.initialize({
      protocolVersion: 1,
      clientCapabilities: {
        fs: {
          readTextFile: true,
          writeTextFile: true,
        },
      },
    });

    const newSessionResponse = await connection.newSession({
      cwd,
      mcpServers: [],
    });

    return { client: client!, connection, newSessionResponse };
  }

  it("should connect to the ACP subprocess", async () => {
    const { client, connection, newSessionResponse } = await setupTestSession("./");

    await connection.prompt({
      prompt: [
        {
          type: "text",
          text: "Hello",
        },
      ],
      sessionId: newSessionResponse.sessionId,
    });

    expect(client.takeReceivedText()).not.toEqual("");
  }, 30000);

  it("should include available commands", async () => {
    const { client, connection, newSessionResponse } = await setupTestSession(__dirname);

    const commands = await client.availableCommandsPromise;

    expect(commands).toContainEqual({
      name: "quick-math",
      description: "10 * 3 = 30 (project)",
      input: null,
    });
    expect(commands).toContainEqual({
      name: "say-hello",
      description: "Say hello (project)",
      input: { hint: "name" },
    });

    await connection.prompt({
      prompt: [
        {
          type: "text",
          text: "/quick-math",
        },
      ],
      sessionId: newSessionResponse.sessionId,
    });

    expect(client.takeReceivedText()).toContain("30");

    await connection.prompt({
      prompt: [
        {
          type: "text",
          text: "/say-hello GPT-5",
        },
      ],
      sessionId: newSessionResponse.sessionId,
    });

    expect(client.takeReceivedText()).toContain("Hello GPT-5");
  }, 30000);

  it("/compact works", async () => {
    const { client, connection, newSessionResponse } = await setupTestSession(__dirname);

    const commands = await client.availableCommandsPromise;

    expect(commands).toContainEqual({
      description: "Free up context by summarizing the conversation so far",
      input: {
        hint: "<optional custom summarization instructions>",
      },
      name: "compact",
    });

    // Build up enough conversation that there's something to compact. The SDK
    // refuses to compact a conversation with too few message groups.
    for (let i = 0; i < 6; i++) {
      await connection.prompt({
        prompt: [{ type: "text", text: `Reply with just the number ${i}.` }],
        sessionId: newSessionResponse.sessionId,
      });
      client.takeReceivedText();
    }

    await connection.prompt({
      prompt: [
        {
          type: "text",
          text: "/compact",
        },
      ],
      sessionId: newSessionResponse.sessionId,
    });

    expect(client.takeReceivedText()).toContain("Compacting...\n\nCompacting completed.");
  }, 60000);
});

describe("tool conversions", () => {
  it("should handle Bash nicely", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01VtsS2mxUFwpBJZYd7BmbC9",
      name: "Bash",
      input: {
        command: "rm README.md.rm",
        description: "Delete README.md.rm file",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "execute",
      title: "rm README.md.rm",
      content: [
        {
          content: {
            text: "Delete README.md.rm file",
            type: "text",
          },
          type: "content",
        },
      ],
    });
  });

  it("should handle Glob nicely", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01VtsS2mxUFwpBJZYd7BmbC9",
      name: "Glob",
      input: {
        pattern: "*/**.ts",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "search",
      title: "Find `*/**.ts`",
      content: [],
      locations: [],
    });
  });

  it("should handle Task tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01ANYHYDsXcDPKgxhg7us9bj",
      name: "Task",
      input: {
        description: "Handle user's work request",
        prompt:
          'The user has asked me to "Create a Task to do the work!" but hasn\'t specified what specific work they want done. I need to:\n\n1. First understand what work needs to be done by examining the current state of the repository\n2. Look at the git status to see what files have been modified\n3. Check if there are any obvious tasks that need completion based on the current state\n4. If the work isn\'t clear from the context, ask the user to specify what work they want accomplished\n\nThe git status shows: "M src/tests/acp-agent.test.ts" - there\'s a modified test file that might need attention.\n\nPlease examine the repository state and determine what work needs to be done, then either complete it or ask the user for clarification on the specific task they want accomplished.',
        subagent_type: "general-purpose",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "think",
      title: "Handle user's work request",
      content: [
        {
          content: {
            text: 'The user has asked me to "Create a Task to do the work!" but hasn\'t specified what specific work they want done. I need to:\n\n1. First understand what work needs to be done by examining the current state of the repository\n2. Look at the git status to see what files have been modified\n3. Check if there are any obvious tasks that need completion based on the current state\n4. If the work isn\'t clear from the context, ask the user to specify what work they want accomplished\n\nThe git status shows: "M src/tests/acp-agent.test.ts" - there\'s a modified test file that might need attention.\n\nPlease examine the repository state and determine what work needs to be done, then either complete it or ask the user for clarification on the specific task they want accomplished.',
            type: "text",
          },
          type: "content",
        },
      ],
    });
  });

  it("should handle Grep tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_016j8oGSD3eAZ9KT62Y7Jsjb",
      name: "Grep",
      input: {
        pattern: ".*",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "search",
      title: 'grep ".*"',
      content: [],
    });
  });

  it("should handle Write tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01ABC123XYZ789",
      name: "Write",
      input: {
        file_path: "/Users/test/project/example.txt",
        content: "Hello, World!\nThis is test content.",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "edit",
      title: "Write /Users/test/project/example.txt",
      content: [
        {
          type: "diff",
          path: "/Users/test/project/example.txt",
          oldText: null,
          newText: "Hello, World!\nThis is test content.",
        },
      ],
      locations: [{ path: "/Users/test/project/example.txt" }],
    });
  });

  it("should handle Write tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01GHI789JKL456",
      name: "Write",
      input: {
        file_path: "/Users/test/project/config.json",
        content: '{"version": "1.0.0"}',
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "edit",
      title: "Write /Users/test/project/config.json",
      content: [
        {
          type: "diff",
          path: "/Users/test/project/config.json",
          oldText: null,
          newText: '{"version": "1.0.0"}',
        },
      ],
      locations: [{ path: "/Users/test/project/config.json" }],
    });
  });

  it("should handle Edit tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01EDIT123",
      name: "Edit",
      input: {
        file_path: "/Users/test/project/test.txt",
        old_string: "old text",
        new_string: "new text",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "edit",
      title: "Edit /Users/test/project/test.txt",
      content: [
        {
          type: "diff",
          path: "/Users/test/project/test.txt",
          oldText: "old text",
          newText: "new text",
        },
      ],
      locations: [{ path: "/Users/test/project/test.txt" }],
    });
  });

  it("should handle Edit tool calls with replace_all", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01EDIT456",
      name: "Edit",
      input: {
        replace_all: false,
        file_path: "/Users/benbrandt/github/codex-acp/src/thread.rs",
        old_string:
          "struct PromptState {\n    active_command: Option<ActiveCommand>,\n    active_web_search: Option<String>,\n}",
        new_string:
          "struct PromptState {\n    active_commands: HashMap<String, ActiveCommand>,\n    active_web_search: Option<String>,\n}",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "edit",
      title: "Edit /Users/benbrandt/github/codex-acp/src/thread.rs",
      content: [
        {
          type: "diff",
          path: "/Users/benbrandt/github/codex-acp/src/thread.rs",
          oldText:
            "struct PromptState {\n    active_command: Option<ActiveCommand>,\n    active_web_search: Option<String>,\n}",
          newText:
            "struct PromptState {\n    active_commands: HashMap<String, ActiveCommand>,\n    active_web_search: Option<String>,\n}",
        },
      ],
      locations: [{ path: "/Users/benbrandt/github/codex-acp/src/thread.rs" }],
    });
  });

  it("should handle Edit tool calls without file_path", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01EDIT789",
      name: "Edit",
      input: {},
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "edit",
      title: "Edit",
      content: [],
      locations: [],
    });
  });

  it("should handle Read tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01MNO456PQR789",
      name: "Read",
      input: {
        file_path: "/Users/test/project/readme.md",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "read",
      title: "Read /Users/test/project/readme.md",
      content: [],
      locations: [{ path: "/Users/test/project/readme.md", line: 1 }],
    });
  });

  it("should handle Read tool calls", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01YZA789BCD123",
      name: "Read",
      input: {
        file_path: "/Users/test/project/data.json",
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "read",
      title: "Read /Users/test/project/data.json",
      content: [],
      locations: [{ path: "/Users/test/project/data.json", line: 1 }],
    });
  });

  it("should handle Read with limit", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01EFG456HIJ789",
      name: "Read",
      input: {
        file_path: "/Users/test/project/large.txt",
        limit: 100,
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "read",
      title: "Read /Users/test/project/large.txt (1 - 100)",
      content: [],
      locations: [{ path: "/Users/test/project/large.txt", line: 1 }],
    });
  });

  it("should handle Read with offset and limit", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01KLM789NOP456",
      name: "Read",
      input: {
        file_path: "/Users/test/project/large.txt",
        offset: 50,
        limit: 100,
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "read",
      title: "Read /Users/test/project/large.txt (50 - 149)",
      content: [],
      locations: [{ path: "/Users/test/project/large.txt", line: 50 }],
    });
  });

  it("should handle Read with only offset", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01QRS123TUV789",
      name: "Read",
      input: {
        file_path: "/Users/test/project/large.txt",
        offset: 200,
      },
    };

    expect(toolInfoFromToolUse(tool_use)).toStrictEqual({
      kind: "read",
      title: "Read /Users/test/project/large.txt (from line 200)",
      content: [],
      locations: [{ path: "/Users/test/project/large.txt", line: 200 }],
    });
  });

  it("should use relative path in title when cwd is provided", () => {
    const tool_use = {
      type: "tool_use",
      id: "toolu_01READ_CWD",
      name: "Read",
      input: { file_path: "/Users/test/project/src/main.ts" },
    };

    const result = toolInfoFromToolUse(tool_use, false, "/Users/test/project");
    expect(result.title).toBe("Read src/main.ts");
    // locations.path stays absolute for navigation
    expect(result.locations).toStrictEqual([{ path: "/Users/test/project/src/main.ts", line: 1 }]);
  });

  it("should handle plan entries", () => {
    const received: SDKAssistantMessage = {
      type: "assistant",
      message: {
        id: "msg_017eNosJgww7F5qD4a8BcAcx",
        type: "message",
        role: "assistant",
        container: null,
        model: "claude-sonnet-4-20250514",
        content: [
          {
            type: "tool_use",
            id: "toolu_01HaXZ4LfdchSeSR8ygt4zyq",
            name: "TodoWrite",
            input: {
              todos: [
                {
                  content: "Analyze existing test coverage and identify gaps",
                  status: "in_progress",
                  activeForm: "Analyzing existing test coverage",
                },
                {
                  content: "Add comprehensive edge case tests",
                  status: "pending",
                  activeForm: "Adding comprehensive edge case tests",
                },
                {
                  content: "Add performance and timing tests",
                  status: "pending",
                  activeForm: "Adding performance and timing tests",
                },
                {
                  content: "Add error handling and panic behavior tests",
                  status: "pending",
                  activeForm: "Adding error handling tests",
                },
                {
                  content: "Add concurrent access and race condition tests",
                  status: "pending",
                  activeForm: "Adding concurrent access tests",
                },
                {
                  content: "Add tests for Each function with various data types",
                  status: "pending",
                  activeForm: "Adding Each function tests",
                },
                {
                  content: "Add benchmark tests for performance measurement",
                  status: "pending",
                  activeForm: "Adding benchmark tests",
                },
                {
                  content: "Improve test organization and helper functions",
                  status: "pending",
                  activeForm: "Improving test organization",
                },
              ],
            },
          },
        ],
        stop_reason: null,
        stop_sequence: null,
        stop_details: null,
        diagnostics: null,
        usage: {
          input_tokens: 6,
          cache_creation_input_tokens: 326,
          cache_read_input_tokens: 17265,
          cache_creation: {
            ephemeral_5m_input_tokens: 326,
            ephemeral_1h_input_tokens: 0,
          },
          output_tokens: 1,
          service_tier: "standard",
          server_tool_use: null,
          inference_geo: null,
          iterations: null,
          output_tokens_details: null,
          speed: null,
        },
        context_management: null,
      },
      parent_tool_use_id: null,
      session_id: "d056596f-e328-41e9-badd-b07122ae5227",
      uuid: "b7c3330c-de8f-4bba-ac53-68c7f76ffeb5",
    };
    expect(
      toAcpNotifications(
        received.message.content,
        received.message.role,
        "test",
        {},
        {} as AgentSideConnection,
        console,
      ),
    ).toStrictEqual([
      {
        sessionId: "test",
        update: {
          sessionUpdate: "plan",
          entries: [
            {
              content: "Analyze existing test coverage and identify gaps",
              priority: "medium",
              status: "in_progress",
            },
            {
              content: "Add comprehensive edge case tests",
              priority: "medium",
              status: "pending",
            },
            {
              content: "Add performance and timing tests",
              priority: "medium",
              status: "pending",
            },
            {
              content: "Add error handling and panic behavior tests",
              priority: "medium",
              status: "pending",
            },
            {
              content: "Add concurrent access and race condition tests",
              priority: "medium",
              status: "pending",
            },
            {
              content: "Add tests for Each function with various data types",
              priority: "medium",
              status: "pending",
            },
            {
              content: "Add benchmark tests for performance measurement",
              priority: "medium",
              status: "pending",
            },
            {
              content: "Improve test organization and helper functions",
              priority: "medium",
              status: "pending",
            },
          ],
        },
      },
    ]);
  });

  it("should return empty update for successful edit result", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "Edit",
      input: {
        file_path: "/Users/test/project/test.txt",
        old_string: "old",
        new_string: "new",
      },
    };

    const toolResult = {
      content: [
        {
          type: "text" as const,
          text: "not valid json",
        },
      ],
      tool_use_id: "test",
      is_error: false,
      type: "tool_result" as const,
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    // Should return empty object when parsing fails
    expect(update).toEqual({});
  });

  it("should return content update for edit failure", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "Edit",
      input: {
        file_path: "/Users/test/project/test.txt",
        old_string: "old",
        new_string: "new",
      },
    };

    const toolResult = {
      content: [
        {
          type: "text" as const,
          text: "Failed to find `old_string`",
        },
      ],
      tool_use_id: "test",
      is_error: true,
      type: "tool_result" as const,
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    // Should return empty object when parsing fails
    expect(update).toEqual({
      content: [
        {
          content: { type: "text", text: "```\nFailed to find `old_string`\n```" },
          type: "content",
        },
      ],
    });
  });

  it("should transform tool_reference content to valid ACP content", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "ToolSearch",
      input: { query: "test" },
    };

    const toolResult: BetaToolResultBlockParam = {
      content: [
        {
          type: "tool_reference",
          tool_name: "some_discovered_tool",
        },
      ],
      tool_use_id: "toolu_01MNO345",
      is_error: false,
      type: "tool_result",
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    expect(update).toEqual({
      content: [
        {
          type: "content",
          content: { type: "text", text: "Tool: some_discovered_tool" },
        },
      ],
    });
  });

  it("should transform web_search_result content to valid ACP content", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "WebSearch",
      input: { query: "test" },
    };

    const toolResult: BetaWebSearchToolResultBlockParam = {
      content: [
        {
          type: "web_search_result",
          title: "Test Result",
          url: "https://example.com",
          encrypted_content: "...",
          page_age: null,
        },
      ],
      tool_use_id: "toolu_01MNO345",
      type: "web_search_tool_result",
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    expect(update).toEqual({
      content: [
        {
          type: "content",
          content: { type: "text", text: "Test Result (https://example.com)" },
        },
      ],
    });
  });

  it("should transform web_search_tool_result_error to valid ACP content", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "WebSearch",
      input: { query: "test" },
    };

    const toolResult: BetaWebSearchToolResultBlockParam = {
      content: {
        type: "web_search_tool_result_error",
        error_code: "unavailable",
      },
      tool_use_id: "toolu_01MNO345",
      type: "web_search_tool_result",
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    expect(update).toEqual({
      content: [
        {
          type: "content",
          content: { type: "text", text: "Error: unavailable" },
        },
      ],
    });
  });

  it("should transform code_execution_result content to valid ACP content", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "CodeExecution",
      input: {},
    };

    const toolResult: BetaCodeExecutionToolResultBlockParam = {
      content: {
        type: "code_execution_result",
        stdout: "Hello World",
        stderr: "",
        return_code: 0,
        content: [],
      },
      tool_use_id: "toolu_01MNO345",
      type: "code_execution_tool_result",
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    expect(update).toEqual({
      content: [
        {
          type: "content",
          content: { type: "text", text: "Output: Hello World" },
        },
      ],
    });
  });

  it("should transform web_fetch_result content to valid ACP content", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "WebFetch",
      input: { url: "https://example.com" },
    };

    const toolResult: BetaWebFetchToolResultBlockParam = {
      content: {
        type: "web_fetch_result",
        url: "https://example.com",
        content: {
          type: "document",
          citations: null,
          title: null,
          source: { type: "text", media_type: "text/plain", data: "Page content here" },
        },
      },
      tool_use_id: "toolu_01MNO345",
      type: "web_fetch_tool_result",
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    expect(update).toEqual({
      content: [
        {
          type: "content",
          content: { type: "text", text: "Fetched: https://example.com" },
        },
      ],
    });
  });

  it("should transform tool_search_tool_search_result to valid ACP content", () => {
    const toolUse = {
      type: "tool_use",
      id: "toolu_01MNO345",
      name: "ToolSearch",
      input: { query: "test" },
    };

    const toolResult: BetaToolSearchToolResultBlockParam = {
      content: {
        type: "tool_search_tool_search_result",
        tool_references: [
          { type: "tool_reference", tool_name: "tool_a" },
          { type: "tool_reference", tool_name: "tool_b" },
        ],
      },
      tool_use_id: "toolu_01MNO345",
      type: "tool_search_tool_result",
    };

    const update = toolUpdateFromToolResult(toolResult, toolUse);

    expect(update).toEqual({
      content: [
        {
          type: "content",
          content: { type: "text", text: "Tools found: tool_a, tool_b" },
        },
      ],
    });
  });
});

describe("toDisplayPath", () => {
  it("should relativize paths inside cwd and keep absolute paths outside", () => {
    expect(toDisplayPath("/Users/test/project/src/main.ts", "/Users/test/project")).toBe(
      "src/main.ts",
    );
    expect(toDisplayPath("/etc/hosts", "/Users/test/project")).toBe("/etc/hosts");
    expect(toDisplayPath("/Users/test/project/src/main.ts")).toBe(
      "/Users/test/project/src/main.ts",
    );
    // Partial directory name match should not be treated as inside cwd
    expect(toDisplayPath("/Users/test/project-other/file.ts", "/Users/test/project")).toBe(
      "/Users/test/project-other/file.ts",
    );
  });
});

describe("toolUpdateFromDiffToolResponse", () => {
  it("should return empty for non-object input", () => {
    expect(toolUpdateFromDiffToolResponse(null)).toEqual({});
    expect(toolUpdateFromDiffToolResponse(undefined)).toEqual({});
    expect(toolUpdateFromDiffToolResponse("string")).toEqual({});
  });

  it("should return empty when filePath or structuredPatch is missing", () => {
    expect(toolUpdateFromDiffToolResponse({})).toEqual({});
    expect(toolUpdateFromDiffToolResponse({ filePath: "/foo.ts" })).toEqual({});
    expect(toolUpdateFromDiffToolResponse({ structuredPatch: [] })).toEqual({});
  });

  it("should build diff content from a single-hunk structuredPatch", () => {
    const toolResponse = {
      filePath: "/Users/test/project/test.txt",
      structuredPatch: [
        {
          oldStart: 1,
          oldLines: 3,
          newStart: 1,
          newLines: 3,
          lines: [" context before", "-old line", "+new line", " context after"],
        },
      ],
    };

    expect(toolUpdateFromDiffToolResponse(toolResponse)).toEqual({
      content: [
        {
          type: "diff",
          path: "/Users/test/project/test.txt",
          oldText: "context before\nold line\ncontext after",
          newText: "context before\nnew line\ncontext after",
        },
      ],
      locations: [{ path: "/Users/test/project/test.txt", line: 1 }],
    });
  });

  it("should build multiple diff content blocks for replaceAll with multiple hunks", () => {
    const toolResponse = {
      filePath: "/Users/test/project/file.ts",
      structuredPatch: [
        {
          oldStart: 5,
          oldLines: 1,
          newStart: 5,
          newLines: 1,
          lines: ["-oldValue", "+newValue"],
        },
        {
          oldStart: 20,
          oldLines: 1,
          newStart: 20,
          newLines: 1,
          lines: ["-oldValue", "+newValue"],
        },
      ],
    };

    expect(toolUpdateFromDiffToolResponse(toolResponse)).toEqual({
      content: [
        {
          type: "diff",
          path: "/Users/test/project/file.ts",
          oldText: "oldValue",
          newText: "newValue",
        },
        {
          type: "diff",
          path: "/Users/test/project/file.ts",
          oldText: "oldValue",
          newText: "newValue",
        },
      ],
      locations: [
        { path: "/Users/test/project/file.ts", line: 5 },
        { path: "/Users/test/project/file.ts", line: 20 },
      ],
    });
  });

  it("should handle deletion (newText becomes empty string)", () => {
    const toolResponse = {
      filePath: "/Users/test/project/file.ts",
      structuredPatch: [
        {
          oldStart: 10,
          oldLines: 2,
          newStart: 10,
          newLines: 1,
          lines: [" context", "-removed line"],
        },
      ],
    };

    expect(toolUpdateFromDiffToolResponse(toolResponse)).toEqual({
      content: [
        {
          type: "diff",
          path: "/Users/test/project/file.ts",
          oldText: "context\nremoved line",
          newText: "context",
        },
      ],
      locations: [{ path: "/Users/test/project/file.ts", line: 10 }],
    });
  });

  it("should return empty for empty structuredPatch array", () => {
    const toolResponse = {
      filePath: "/Users/test/project/file.ts",
      structuredPatch: [],
    };

    expect(toolUpdateFromDiffToolResponse(toolResponse)).toEqual({});
  });
});

describe("stripLocalCommandMetadata", () => {
  it("returns null for strings that are pure marker metadata", () => {
    expect(stripLocalCommandMetadata("<command-name>/model</command-name>")).toBeNull();
    expect(
      stripLocalCommandMetadata("<local-command-stdout>out</local-command-stdout>"),
    ).toBeNull();
    expect(
      stripLocalCommandMetadata("<local-command-stderr>err</local-command-stderr>"),
    ).toBeNull();
    expect(
      stripLocalCommandMetadata(
        "<command-name>/model</command-name>\n            <command-message>model</command-message>\n            <command-args>opus</command-args>",
      ),
    ).toBeNull();
  });

  it("returns the string unchanged for real content", () => {
    expect(stripLocalCommandMetadata("hi")).toBe("hi");
    expect(stripLocalCommandMetadata("please run /model with args")).toBe(
      "please run /model with args",
    );
  });

  // Regression: in the original bug report the entire /model preamble and
  // the user's real "hi" prompt were concatenated into a single message.
  // We want to strip the marker tags and preserve the real prose, not drop
  // the whole message.
  it("strips marker tags from mixed-content strings, preserving real prose", () => {
    const mixed =
      "<command-name>/model</command-name>\n            <command-message>model</command-message>\n            <command-args>opus</command-args>" +
      "<local-command-stdout>Set model to opus (claude-opus-4-7)</local-command-stdout>" +
      "<command-name>/model</command-name>\n            <command-message>model</command-message>\n            <command-args>opus[1m]</command-args>" +
      "<local-command-stdout>Set model to opus[1m] (claude-opus-4-7[1m])</local-command-stdout>" +
      "hi";
    const stripped = stripLocalCommandMetadata(mixed);
    expect(typeof stripped).toBe("string");
    expect(stripped as string).not.toContain("<command-name>");
    expect(stripped as string).not.toContain("<command-message>");
    expect(stripped as string).not.toContain("<command-args>");
    expect(stripped as string).not.toContain("<local-command-stdout>");
    expect((stripped as string).trimEnd()).toMatch(/hi$/);
  });

  it("drops marker-only blocks from mixed arrays, keeping real blocks", () => {
    const result = stripLocalCommandMetadata([
      { type: "text", text: "<command-name>/model</command-name>" },
      { type: "text", text: "<local-command-stdout>ok</local-command-stdout>" },
      { type: "text", text: "hi" },
    ]);
    expect(result).toEqual([{ type: "text", text: "hi" }]);
  });

  it("returns null when every block is a marker", () => {
    expect(
      stripLocalCommandMetadata([
        { type: "text", text: "<command-name>/model</command-name>" },
        { type: "text", text: "<local-command-stdout>ok</local-command-stdout>" },
      ]),
    ).toBeNull();
  });

  it("strips tags inside a text block while keeping the trailing prose", () => {
    const result = stripLocalCommandMetadata([
      {
        type: "text",
        text: "<command-name>/model</command-name><local-command-stdout>ok</local-command-stdout>hi",
      },
    ]);
    expect(result).toEqual([{ type: "text", text: "hi" }]);
  });

  it("leaves non-text blocks alone", () => {
    const image = { type: "image", source: { type: "base64", data: "", media_type: "image/png" } };
    const result = stripLocalCommandMetadata([
      { type: "text", text: "<command-name>/model</command-name>" },
      image,
    ]);
    expect(result).toEqual([image]);
  });

  it("handles null/undefined/non-container shapes", () => {
    expect(stripLocalCommandMetadata(null)).toBeNull();
    expect(stripLocalCommandMetadata(undefined)).toBeUndefined();
    expect(stripLocalCommandMetadata({ arbitrary: "object" })).toEqual({ arbitrary: "object" });
  });
});

describe("isLocalCommandMetadata", () => {
  it("is true when stripping leaves nothing", () => {
    expect(isLocalCommandMetadata("<command-name>/model</command-name>")).toBe(true);
    expect(
      isLocalCommandMetadata([{ type: "text", text: "<command-name>/model</command-name>" }]),
    ).toBe(true);
  });

  it("is false when real content survives stripping", () => {
    expect(isLocalCommandMetadata("hi")).toBe(false);
    expect(isLocalCommandMetadata("<command-name>/model</command-name>hi")).toBe(false);
    expect(
      isLocalCommandMetadata([
        { type: "text", text: "<command-name>/model</command-name>" },
        { type: "text", text: "hi" },
      ]),
    ).toBe(false);
  });
});

describe("escape markdown", () => {
  it("should escape markdown characters", () => {
    let text = "Hello *world*!";
    let escaped = markdownEscape(text);
    expect(escaped).toEqual("```\nHello *world*!\n```");

    text = "for example:\n```markdown\nHello *world*!\n```\n";
    escaped = markdownEscape(text);
    expect(escaped).toEqual("````\nfor example:\n```markdown\nHello *world*!\n```\n````");
  });
});

describe("prompt conversion", () => {
  it("should not change built-in slash commands", () => {
    const message = promptToClaude({
      sessionId: "test",
      prompt: [
        {
          type: "text",
          text: "/compact args",
        },
      ],
    });
    expect(message.message.content).toEqual([
      {
        text: "/compact args",
        type: "text",
      },
    ]);
  });

  it("should remove MCP prefix from MCP slash commands", () => {
    const message = promptToClaude({
      sessionId: "test",
      prompt: [
        {
          type: "text",
          text: "/mcp:server:name args",
        },
      ],
    });
    expect(message.message.content).toEqual([
      {
        text: "/server:name (MCP) args",
        type: "text",
      },
    ]);
  });
});

describe.skipIf(!process.env.RUN_INTEGRATION_TESTS)("SDK behavior", () => {
  it("finds vendored cli path", async () => {
    const path = await claudeCliPath();
    expect(path).toMatch(/@anthropic-ai\/claude-agent-sdk-[^/]+\/claude(\.exe)?$/);
  });

  it("query has a 'default' model", async () => {
    const q = query({ prompt: "hi" });
    const models = await q.supportedModels();
    const defaultModel = models.find((m) => m.value === "default");
    expect(defaultModel).toBeDefined();
  }, 10000);

  it("custom session id", async () => {
    const sessionId = randomUUID();
    const q = query({
      prompt: "hi",
      options: {
        systemPrompt: { type: "preset", preset: "claude_code" },
        sessionId,
        settingSources: ["user", "project", "local"],
        includePartialMessages: true,
      },
    });

    const { value } = await q.next();
    expect(value).toMatchObject({ type: "system", session_id: sessionId });
  }, 10000);
});

describe("permission requests", () => {
  it("should include title field in tool permission request structure", () => {
    // Test various tool types to ensure title is correctly generated
    const testCases = [
      {
        toolUse: {
          type: "tool_use" as const,
          id: "test-1",
          name: "Write",
          input: { file_path: "/test/file.txt", content: "test" },
        },
        expectedTitlePart: "/test/file.txt",
      },
      {
        toolUse: {
          type: "tool_use" as const,
          id: "test-2",
          name: "Bash",
          input: { command: "ls -la", description: "List files" },
        },
        expectedTitlePart: "ls -la",
      },
      {
        toolUse: {
          type: "tool_use" as const,
          id: "test-3",
          name: "Read",
          input: { file_path: "/test/data.json" },
        },
        expectedTitlePart: "/test/data.json",
      },
    ];

    for (const testCase of testCases) {
      // Get the tool info that would be used in requestPermission
      const toolInfo = toolInfoFromToolUse(testCase.toolUse);

      // Verify toolInfo has a title
      expect(toolInfo.title).toBeDefined();
      expect(toolInfo.title).toContain(testCase.expectedTitlePart);

      // Verify the structure that our fix creates for requestPermission
      // We now spread the full toolInfo (title, kind, content, locations)
      const requestStructure = {
        toolCall: {
          toolCallId: testCase.toolUse.id,
          rawInput: testCase.toolUse.input,
          ...toolInfo,
        },
      };

      // Ensure the title field is present and populated
      expect(requestStructure.toolCall.title).toBeDefined();
      expect(requestStructure.toolCall.title).toContain(testCase.expectedTitlePart);

      // Ensure kind is included so the client can render appropriate UI
      expect(requestStructure.toolCall.kind).toBeDefined();
      expect(typeof requestStructure.toolCall.kind).toBe("string");

      // Ensure content is included so the client always has tool call details
      expect(requestStructure.toolCall.content).toBeDefined();
      expect(Array.isArray(requestStructure.toolCall.content)).toBe(true);
    }
  });

  describe("describeAlwaysAllow", () => {
    it("falls back to naming the whole tool when no suggestions are provided", () => {
      expect(describeAlwaysAllow(undefined, "Bash")).toBe("Always Allow all Bash");
      expect(describeAlwaysAllow([], "Read")).toBe("Always Allow all Read");
    });

    it("includes the scoped rule content from a suggestion", () => {
      const label = describeAlwaysAllow(
        [
          {
            type: "addRules",
            rules: [{ toolName: "Bash", ruleContent: "npm test:*" }],
            behavior: "allow",
            destination: "session",
          },
        ],
        "Bash",
      );
      expect(label).toBe("Always Allow Bash(npm test:*)");
    });

    it("indicates a tool-wide rule when the suggestion has no ruleContent", () => {
      const label = describeAlwaysAllow(
        [
          {
            type: "addRules",
            rules: [{ toolName: "Read" }],
            behavior: "allow",
            destination: "session",
          },
        ],
        "Read",
      );
      expect(label).toBe("Always Allow all Read");
    });

    it("joins multiple rules and directory suggestions", () => {
      const label = describeAlwaysAllow(
        [
          {
            type: "addRules",
            rules: [
              { toolName: "Bash", ruleContent: "git status" },
              { toolName: "Bash", ruleContent: "git diff:*" },
            ],
            behavior: "allow",
            destination: "session",
          },
          {
            type: "addDirectories",
            directories: ["/tmp/work"],
            destination: "session",
          },
        ],
        "Bash",
      );
      expect(label).toBe("Always Allow Bash(git status), Bash(git diff:*) and access to /tmp/work");
    });

    it("ignores non-allow rules and falls back when nothing is left", () => {
      const label = describeAlwaysAllow(
        [
          {
            type: "addRules",
            rules: [{ toolName: "Bash", ruleContent: "rm -rf:*" }],
            behavior: "deny",
            destination: "session",
          },
        ],
        "Bash",
      );
      expect(label).toBe("Always Allow all Bash");
    });
  });
});

describe("stop reason propagation", () => {
  function createMockAgent() {
    const mockClient = {
      sessionUpdate: async () => {},
    } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function createResultMessage(overrides: {
    subtype: "success" | "error_during_execution";
    stop_reason: string | null;
    is_error: boolean;
    result?: string;
    errors?: string[];
  }) {
    return {
      type: "result" as const,
      subtype: overrides.subtype,
      stop_reason: overrides.stop_reason,
      is_error: overrides.is_error,
      result: overrides.result ?? "",
      errors: overrides.errors ?? [],
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
    };
  }

  function injectSession(agent: ClaudeAcpAgent, messages: any[]) {
    const input = new Pushable<any>();
    async function* messageGenerator() {
      // Wait for the prompt to push its user message so we can replay it
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* messages;
    }
    agent.sessions["test-session"] = {
      query: messageGenerator() as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: {
        currentModeId: "default",
        availableModes: [],
      },
      models: {
        currentModelId: "default",
        availableModels: [],
      },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
  }

  it("should return max_tokens when success result has stop_reason max_tokens", async () => {
    const agent = createMockAgent();
    injectSession(agent, [
      createResultMessage({ subtype: "success", stop_reason: "max_tokens", is_error: false }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("max_tokens");
  });

  it("should return max_tokens when success result has stop_reason max_tokens and is_error true", async () => {
    const agent = createMockAgent();
    injectSession(agent, [
      createResultMessage({
        subtype: "success",
        stop_reason: "max_tokens",
        is_error: true,
        result: "Token limit reached",
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("max_tokens");
  });

  it("should return max_tokens when error_during_execution has stop_reason max_tokens", async () => {
    const agent = createMockAgent();
    injectSession(agent, [
      createResultMessage({
        subtype: "error_during_execution",
        stop_reason: "max_tokens",
        is_error: true,
        errors: ["some error"],
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("max_tokens");
  });

  it("should return end_turn for success with null stop_reason", async () => {
    const agent = createMockAgent();
    injectSession(agent, [
      createResultMessage({ subtype: "success", stop_reason: null, is_error: false }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("end_turn");
  });

  it("should consume background task results and return the prompt's own result", async () => {
    const agent = createMockAgent();
    const input = new Pushable<any>();

    const backgroundTaskResult = createResultMessage({
      subtype: "success",
      stop_reason: null,
      is_error: false,
    });
    // Background task used some tokens
    backgroundTaskResult.usage.input_tokens = 100;
    backgroundTaskResult.usage.output_tokens = 50;

    const promptResult = createResultMessage({
      subtype: "success",
      stop_reason: null,
      is_error: false,
    });

    async function* messageGenerator() {
      // Background task init + result arrive before our prompt's replay
      yield { type: "system", subtype: "init", session_id: "test-session" };
      yield backgroundTaskResult;

      // Now the prompt's user message replay arrives
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage } = await iter.next();
      yield {
        type: "user",
        message: userMessage.message,
        parent_tool_use_id: null,
        uuid: userMessage.uuid,
        session_id: "test-session",
        isReplay: true,
      };

      // Then the prompt's own result
      yield promptResult;
      yield { type: "system", subtype: "session_state_changed", state: "idle" };
    }

    agent.sessions["test-session"] = {
      query: messageGenerator() as any,
      input,
      cwd: "/tmp/test",
      sessionFingerprint: JSON.stringify({ cwd: "/tmp/test", mcpServers: [] }),
      cancelled: false,
      modes: {
        currentModeId: "default",
        availableModes: [],
      },
      models: {
        currentModelId: "default",
        availableModels: [],
      },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      abortController: new AbortController(),
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("end_turn");
    // Usage should include both background task and prompt result tokens
    expect(response.usage?.inputTokens).toBe(
      backgroundTaskResult.usage.input_tokens + promptResult.usage.input_tokens,
    );
    expect(response.usage?.outputTokens).toBe(
      backgroundTaskResult.usage.output_tokens + promptResult.usage.output_tokens,
    );
  });

  it("should throw internal error for success with is_error true and no max_tokens", async () => {
    const agent = createMockAgent();
    injectSession(agent, [
      createResultMessage({
        subtype: "success",
        stop_reason: "end_turn",
        is_error: true,
        result: "Something went wrong",
      }),
    ]);

    await expect(
      agent.prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "test" }],
      }),
    ).rejects.toThrow("Internal error");
  });

  it("forwards SDKAssistantMessage.error as structured data on internal errors", async () => {
    const agent = createMockAgent();
    const assistantMessage: SDKAssistantMessage = {
      type: "assistant",
      parent_tool_use_id: null,
      error: "rate_limit",
      uuid: randomUUID(),
      session_id: "test-session",
      message: {
        id: "msg-1",
        type: "message",
        role: "assistant",
        container: null,
        model: "claude-sonnet-4-20250514",
        content: [],
        stop_reason: "stop_sequence",
        stop_sequence: null,
        usage: {
          input_tokens: 0,
          output_tokens: 0,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
          server_tool_use: { web_search_requests: 0, web_fetch_requests: 0 },
          service_tier: null,
          cache_creation: {
            ephemeral_1h_input_tokens: 0,
            ephemeral_5m_input_tokens: 0,
          },
        } as any,
      } as any,
    };

    injectSession(agent, [
      assistantMessage,
      createResultMessage({
        subtype: "success",
        stop_reason: "end_turn",
        is_error: true,
        result: "You've hit your limit · resets 8pm",
      }),
    ]);

    const err = await agent
      .prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "test" }],
      })
      .then(
        () => null,
        (e) => e,
      );

    expect(err).not.toBeNull();
    expect((err as { data: unknown }).data).toEqual({ errorKind: "rate_limit" });
  });

  it("omits errorKind data when no SDKAssistantMessage.error was observed", async () => {
    const agent = createMockAgent();
    injectSession(agent, [
      createResultMessage({
        subtype: "success",
        stop_reason: "end_turn",
        is_error: true,
        result: "Something went wrong",
      }),
    ]);

    const err = await agent
      .prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "test" }],
      })
      .then(
        () => null,
        (e) => e,
      );

    expect(err).not.toBeNull();
    expect((err as { data: unknown }).data).toBeUndefined();
  });
});

describe("errorKind on thrown send-failure path", () => {
  // Tests for the outer catch block that handles errors thrown by query()
  // (the send-failure / thrown-query path) — errorKindFromThrown() must
  // classify recognisable errors so acpx failover dispatches on the machine
  // signal instead of falling back to string matching.

  function createMockAgent() {
    const mockClient = {
      sessionUpdate: async () => {},
    } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function injectSessionThatThrows(agent: ClaudeAcpAgent, errorToThrow: Error) {
    const input = new Pushable<any>();
    async function* messageGenerator() {
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage } = await iter.next();
      if (userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      throw errorToThrow;
    }
    agent.sessions["test-session"] = {
      query: Object.assign(messageGenerator(), { interrupt: vi.fn() }) as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
  }

  async function captureError(agent: ClaudeAcpAgent) {
    return agent
      .prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] })
      .then(
        () => null,
        (e: unknown) => e,
      );
  }

  it("attaches rate_limit errorKind when the SDK error type is rate_limit_error", async () => {
    const agent = createMockAgent();
    const err = Object.assign(
      new Error("Internal error: You've hit your monthly spend limit · raise it at claude.ai"),
      { type: "rate_limit_error" },
    );
    injectSessionThatThrows(agent, err);
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "rate_limit" });
  });

  it("attaches authentication_failed errorKind when the SDK error type is authentication_error", async () => {
    const agent = createMockAgent();
    const err = Object.assign(new Error("Invalid API key"), { type: "authentication_error" });
    injectSessionThatThrows(agent, err);
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "authentication_failed" });
  });

  it("attaches billing_error errorKind when the SDK error type is billing_error", async () => {
    const agent = createMockAgent();
    const err = Object.assign(new Error("Your account has a billing problem"), {
      type: "billing_error",
    });
    injectSessionThatThrows(agent, err);
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "billing_error" });
  });

  it("attaches rate_limit errorKind via HTTP status 429 when no error type field", async () => {
    const agent = createMockAgent();
    const err = Object.assign(new Error("Too Many Requests"), { status: 429 });
    injectSessionThatThrows(agent, err);
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "rate_limit" });
  });

  it("attaches authentication_failed errorKind via HTTP status 401", async () => {
    const agent = createMockAgent();
    const err = Object.assign(new Error("Unauthorized"), { status: 401 });
    injectSessionThatThrows(agent, err);
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "authentication_failed" });
  });

  it("attaches rate_limit via message heuristic — monthly spend limit phrase", async () => {
    const agent = createMockAgent();
    injectSessionThatThrows(
      agent,
      new Error(
        "Internal error: You've hit your monthly spend limit · raise it at claude.ai/settings/usage",
      ),
    );
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "rate_limit" });
  });

  it("attaches rate_limit via message heuristic — weekly limit phrase", async () => {
    const agent = createMockAgent();
    injectSessionThatThrows(
      agent,
      new Error("Internal error: You've hit your weekly limit · resets 12pm (UTC)"),
    );
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "rate_limit" });
  });

  it("attaches rate_limit via message heuristic — 'out of usage' phrase", async () => {
    const agent = createMockAgent();
    injectSessionThatThrows(agent, new Error("The subscription is out of usage"));
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "rate_limit" });
  });

  it("attaches billing_error via message heuristic — credit balance phrase", async () => {
    const agent = createMockAgent();
    injectSessionThatThrows(agent, new Error("Your credit balance is too low to complete this"));
    const result = await captureError(agent);
    expect(result).not.toBeNull();
    expect((result as { data?: unknown }).data).toEqual({ errorKind: "billing_error" });
  });

  it("does not attach errorKind for generic unrelated errors", async () => {
    const agent = createMockAgent();
    injectSessionThatThrows(agent, new Error("output exceeds the character limit"));
    const result = await captureError(agent);
    // Falls through — raw Error is re-thrown, so result is the Error itself
    expect(result).toBeInstanceOf(Error);
    expect((result as { data?: unknown }).data).toBeUndefined();
  });
});

describe("session/close", () => {
  function createMockAgent() {
    const mockClient = {
      sessionUpdate: async () => {},
    } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function injectSession(agent: ClaudeAcpAgent, sessionId: string) {
    function* empty() {}
    const gen = Object.assign(empty(), { interrupt: vi.fn(), close: vi.fn() });
    agent.sessions[sessionId] = {
      query: gen as any,
      input: new Pushable(),
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: {
        currentModeId: "default",
        availableModes: [],
      },
      models: {
        currentModelId: "default",
        availableModels: [],
      },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    return agent.sessions[sessionId]!;
  }

  it("should close an existing session and remove it", async () => {
    const agent = createMockAgent();
    const session = injectSession(agent, "session-1");

    expect(agent.sessions["session-1"]).toBeDefined();

    const result = await agent.closeSession({ sessionId: "session-1" });

    expect(result).toEqual({});
    expect(agent.sessions["session-1"]).toBeUndefined();
    expect(session.query.interrupt).toHaveBeenCalled();
    expect(session.settingsManager.dispose).toHaveBeenCalled();
  });

  it("should abort the session's abort controller", async () => {
    const agent = createMockAgent();
    const session = injectSession(agent, "session-2");

    expect(session.abortController.signal.aborted).toBe(false);

    await agent.closeSession({ sessionId: "session-2" });

    expect(session.abortController.signal.aborted).toBe(true);
  });

  it("should throw when closing a non-existent session", async () => {
    const agent = createMockAgent();

    await expect(agent.closeSession({ sessionId: "non-existent" })).rejects.toThrow(
      "Session not found",
    );
  });

  it("should not affect other sessions when closing one", async () => {
    const agent = createMockAgent();
    injectSession(agent, "session-a");
    injectSession(agent, "session-b");

    await agent.closeSession({ sessionId: "session-a" });

    expect(agent.sessions["session-a"]).toBeUndefined();
    expect(agent.sessions["session-b"]).toBeDefined();
  });
});

describe("session/delete", () => {
  function createMockAgent() {
    const mockClient = {
      sessionUpdate: async () => {},
    } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function injectSession(agent: ClaudeAcpAgent, sessionId: string) {
    function* empty() {}
    const gen = Object.assign(empty(), { interrupt: vi.fn(), close: vi.fn() });
    agent.sessions[sessionId] = {
      query: gen as any,
      input: new Pushable(),
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    return agent.sessions[sessionId]!;
  }

  beforeEach(() => {
    vi.mocked(deleteSession).mockReset();
    vi.mocked(deleteSession).mockResolvedValue(undefined);
  });

  it("tears down the active session and deletes it from disk", async () => {
    const agent = createMockAgent();
    const session = injectSession(agent, "session-1");

    const result = await agent.unstable_deleteSession({ sessionId: "session-1" });

    expect(result).toEqual({});
    expect(agent.sessions["session-1"]).toBeUndefined();
    expect(session.query.interrupt).toHaveBeenCalled();
    expect(session.settingsManager.dispose).toHaveBeenCalled();
    expect(session.abortController.signal.aborted).toBe(true);
    expect(deleteSession).toHaveBeenCalledWith("session-1");
  });

  it("deletes a session from disk that is not currently active", async () => {
    const agent = createMockAgent();

    const result = await agent.unstable_deleteSession({ sessionId: "not-active" });

    expect(result).toEqual({});
    expect(deleteSession).toHaveBeenCalledWith("not-active");
  });

  it("propagates errors from the SDK delete call", async () => {
    const agent = createMockAgent();
    vi.mocked(deleteSession).mockRejectedValueOnce(new Error("Session not found on disk"));

    await expect(agent.unstable_deleteSession({ sessionId: "missing" })).rejects.toThrow(
      "Session not found on disk",
    );
  });

  it("does not affect other sessions when deleting one", async () => {
    const agent = createMockAgent();
    injectSession(agent, "session-a");
    injectSession(agent, "session-b");

    await agent.unstable_deleteSession({ sessionId: "session-a" });

    expect(agent.sessions["session-a"]).toBeUndefined();
    expect(agent.sessions["session-b"]).toBeDefined();
  });
});

describe("getOrCreateSession param change detection", () => {
  function createMockAgent() {
    const mockClient = {
      sessionUpdate: async () => {},
    } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function injectSession(
    agent: ClaudeAcpAgent,
    sessionId: string,
    opts: { cwd?: string; mcpServers?: { name: string }[] } = {},
  ) {
    const cwd = opts.cwd ?? "/test";
    const mcpServers = (opts.mcpServers ?? []) as any[];
    function* empty() {}
    const gen = Object.assign(empty(), {
      interrupt: vi.fn(),
      close: vi.fn(),
      supportedCommands: vi.fn().mockResolvedValue([]),
    });
    agent.sessions[sessionId] = {
      query: gen as any,
      input: new Pushable(),
      cancelled: false,
      cwd,
      sessionFingerprint: JSON.stringify({
        cwd,
        mcpServers: [...mcpServers].sort((a: any, b: any) => a.name.localeCompare(b.name)),
      }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    return agent.sessions[sessionId]!;
  }

  it("returns cached session when params are unchanged", async () => {
    const agent = createMockAgent();
    const session = injectSession(agent, "s1", { cwd: "/project" });

    await agent.resumeSession({
      sessionId: "s1",
      cwd: "/project",
      mcpServers: [],
    });

    // Session object should be the exact same reference (not recreated)
    expect(agent.sessions["s1"]).toBe(session);
    expect(session.settingsManager.dispose).not.toHaveBeenCalled();
  });

  it("tears down existing session when cwd changes", async () => {
    const agent = createMockAgent();
    const session = injectSession(agent, "s1", { cwd: "/old" });

    // Mock createSession to avoid spawning a real process.
    // It will throw, but we can catch that — we only need to verify
    // the old session was torn down before createSession was attempted.
    const createSessionSpy = vi
      .spyOn(agent as any, "createSession")
      .mockRejectedValue(new Error("mock"));

    await expect(
      agent.resumeSession({ sessionId: "s1", cwd: "/new", mcpServers: [] }),
    ).rejects.toThrow("mock");

    // Old session should have been fully torn down
    expect(session.settingsManager.dispose).toHaveBeenCalled();
    expect(session.abortController.signal.aborted).toBe(true);
    expect(session.query.interrupt).toHaveBeenCalled();
    expect(agent.sessions["s1"]).toBeUndefined();

    // createSession should have been called with the new cwd
    expect(createSessionSpy).toHaveBeenCalledWith(
      expect.objectContaining({ cwd: "/new" }),
      expect.objectContaining({ resume: "s1" }),
    );
  });

  it("tears down existing session when mcpServers change", async () => {
    const agent = createMockAgent();
    const session = injectSession(agent, "s1", { cwd: "/project" });

    const createSessionSpy = vi
      .spyOn(agent as any, "createSession")
      .mockRejectedValue(new Error("mock"));

    await expect(
      agent.resumeSession({
        sessionId: "s1",
        cwd: "/project",
        mcpServers: [{ name: "new-server", command: "node", args: ["server.js"], env: [] }],
      }),
    ).rejects.toThrow("mock");

    expect(session.settingsManager.dispose).toHaveBeenCalled();
    expect(session.abortController.signal.aborted).toBe(true);
    expect(agent.sessions["s1"]).toBeUndefined();
    expect(createSessionSpy).toHaveBeenCalled();
  });

  it("treats mcpServers in different order as unchanged", async () => {
    const agent = createMockAgent();
    const servers = [
      { name: "b-server", command: "node", args: ["b.js"], env: [] },
      { name: "a-server", command: "node", args: ["a.js"], env: [] },
    ] as const;
    const session = injectSession(agent, "s1", {
      cwd: "/project",
      mcpServers: servers as any,
    });

    // Same servers but reversed order — should NOT trigger teardown
    await agent.resumeSession({
      sessionId: "s1",
      cwd: "/project",
      mcpServers: [...servers].reverse() as any,
    });

    expect(agent.sessions["s1"]).toBe(session);
    expect(session.settingsManager.dispose).not.toHaveBeenCalled();
  });
});

describe("FW-12: lazy-resume of out-of-band durable fork id", () => {
  // acpx's Claude copy path replaces the id our session/fork returns with its
  // own durable forked-transcript id, then drives session/set_model (and
  // config ops) on that id over the same connection WITHOUT a prior
  // session/resume. Those ops must lazily resume the durable transcript from
  // disk instead of throwing "Session not found" (-32603) — FW-12.
  function createMockAgent() {
    const mockClient = { sessionUpdate: async () => {} } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function registerLiveSession(agent: ClaudeAcpAgent, sessionId: string, cwd: string) {
    function* empty() {}
    const gen = Object.assign(empty(), {
      interrupt: vi.fn(),
      close: vi.fn(),
      setModel: vi.fn(),
      setPermissionMode: vi.fn(),
      supportedCommands: vi.fn().mockResolvedValue([]),
    });
    agent.sessions[sessionId] = {
      query: gen as any,
      input: new Pushable(),
      cancelled: false,
      cwd,
      sessionFingerprint: "fp",
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    return agent.sessions[sessionId]!;
  }

  it("does not attempt a resume for an unknown id when no fork happened on this connection", async () => {
    const agent = createMockAgent();
    const spy = vi.spyOn(agent as any, "getOrCreateSession");
    await expect(
      agent.unstable_setSessionModel({ sessionId: "never-seen", modelId: "sonnet" }),
    ).rejects.toThrow("Session not found");
    expect(spy).not.toHaveBeenCalled();
  });

  it("lazily resumes the durable fork id on post-fork set_model, using the fork's cwd", async () => {
    const agent = createMockAgent();
    (agent as any).lastForkContext = { cwd: "/fork-cwd", mcpServers: [] };
    const durableId = "durable-fork-id";
    const getOrCreate = vi
      .spyOn(agent as any, "getOrCreateSession")
      .mockImplementation(async (...args: unknown[]) => {
        const p = args[0] as { sessionId: string; cwd: string };
        registerLiveSession(agent, p.sessionId, p.cwd);
        return { sessionId: p.sessionId };
      });
    const updateSpy = vi.spyOn(agent as any, "updateConfigOption").mockResolvedValue(undefined);

    await expect(
      agent.unstable_setSessionModel({ sessionId: durableId, modelId: "sonnet" }),
    ).resolves.toBeUndefined();

    expect(getOrCreate).toHaveBeenCalledWith(
      expect.objectContaining({ sessionId: durableId, cwd: "/fork-cwd" }),
    );
    expect(agent.sessions[durableId]!.query.setModel).toHaveBeenCalledWith("sonnet");
    expect(updateSpy).toHaveBeenCalled();
  });

  it("surfaces the underlying resume error (not opaque 'Session not found') when the durable transcript cannot be resumed", async () => {
    const agent = createMockAgent();
    (agent as any).lastForkContext = { cwd: "/fork-cwd", mcpServers: [] };
    vi.spyOn(agent as any, "getOrCreateSession").mockRejectedValue(
      new Error("No conversation found with session ID"),
    );
    // Fork brick 29efbe0c: when the lazy resume of an out-of-band durable fork id
    // throws, the real reason must reach acpx/the UI so a failed non-default-model
    // fork is diagnosable — it must NOT be collapsed to an opaque "Session not
    // found" (which is reserved for a genuinely-unknown id / no lastForkContext).
    await expect(
      agent.unstable_setSessionModel({ sessionId: "missing-durable", modelId: "sonnet" }),
    ).rejects.toThrow("No conversation found with session ID");
  });

  it("applies the same lazy resume to set_config_option after a fork", async () => {
    const agent = createMockAgent();
    (agent as any).lastForkContext = { cwd: "/fork-cwd", mcpServers: [] };
    const getOrCreate = vi
      .spyOn(agent as any, "getOrCreateSession")
      .mockImplementation(async (...args: unknown[]) => {
        const p = args[0] as { sessionId: string; cwd: string };
        registerLiveSession(agent, p.sessionId, p.cwd);
        return { sessionId: p.sessionId };
      });
    // The mock session advertises no config options, so resolution succeeds and
    // we reach the option lookup — proving the session was resolved (not "Session not found").
    await expect(
      agent.setSessionConfigOption({ sessionId: "durable-2", configId: "model", value: "sonnet" }),
    ).rejects.toThrow("Unknown config option");
    expect(getOrCreate).toHaveBeenCalledWith(
      expect.objectContaining({ sessionId: "durable-2", cwd: "/fork-cwd" }),
    );
  });
});

describe("inferContextWindowFromModel", () => {
  it("infers 1M from a `1m` token in the model id", () => {
    expect(inferContextWindowFromModel("claude-opus-4-6-1m")).toBe(1_000_000);
    expect(inferContextWindowFromModel("opus[1m]")).toBe(1_000_000);
    expect(inferContextWindowFromModel("sonnet[1m]")).toBe(1_000_000);
  });

  it("does not treat `10m`/`41m` as the 1M token", () => {
    expect(inferContextWindowFromModel("claude-foo-10m")).toBeNull();
    expect(inferContextWindowFromModel("claude-opus-41m")).toBeNull();
  });

  it("infers 1M from a '1M context' description when the id has no token", () => {
    // The box-default `default` model shares the base API id `claude-opus-5`
    // with plain `opus`, so only the model-menu description ("Opus 5 with 1M
    // context") reveals its 1M window.
    expect(
      inferContextWindowFromModel(
        "default",
        "Opus 5 with 1M context · Best for everyday, complex tasks",
      ),
    ).toBe(1_000_000);
    expect(inferContextWindowFromModel("opus[1m]", "Opus 1M context")).toBe(1_000_000);
  });

  it("infers 1M for the injected Fable description", () => {
    // injectFableModel sets description: "Fable (1M context)"; the model id
    // "fable" has no `\b1m\b` token, so the description is the only signal.
    expect(inferContextWindowFromModel("fable", "Fable (1M context)")).toBe(1_000_000);
  });

  it("infers 1M for the Fable family by id, with no description (brick ef7be3f5)", () => {
    // REGRESSION: after the CC upgrade the binary natively surfaces the concrete
    // `claude-fable-5`, and the mid-stream usage path infers from the bare SDK
    // model id with NO description (message_start). Without id-based recognition
    // this returns null → the 200k default is advertised for the whole Fable
    // turn (specimen d5f2c995) and the agent compacts as if its window were 200k.
    expect(inferContextWindowFromModel("claude-fable-5")).toBe(1_000_000);
    // The `fable` alias must also be recognised by id alone (no description),
    // since the mid-stream path never carries a description.
    expect(inferContextWindowFromModel("fable")).toBe(1_000_000);
    // A `[1m]` run-hinted Fable id stays 1M too.
    expect(inferContextWindowFromModel("fable[1m]")).toBe(1_000_000);
  });

  it("keeps plain `opus` (base Opus, no 1M-context desc) at the default 200k window", () => {
    // The crux of W13-12: `opus` and `default` share the same base Opus
    // base id; only `default`'s description mentions 1M, so `opus` must NOT be
    // flagged (`null` → caller falls back to DEFAULT_CONTEXT_WINDOW = 200k).
    expect(inferContextWindowFromModel("opus", "Opus")).toBeNull();
  });

  it("does not mis-flag descriptions that mention 1M but not '1M context'", () => {
    expect(inferContextWindowFromModel("haiku", "Fast · up to 1M tokens output")).toBeNull();
    expect(
      inferContextWindowFromModel("sonnet", "Sonnet 5 · Efficient for routine tasks"),
    ).toBeNull();
  });

  it("returns null with no id token and no description", () => {
    expect(inferContextWindowFromModel("default")).toBeNull();
    expect(inferContextWindowFromModel("claude-opus-5")).toBeNull();
  });
});

describe("usage_update computation", () => {
  function createAssistantMessage(overrides: {
    model: string;
    usage?: {
      input_tokens: number;
      output_tokens: number;
      cache_read_input_tokens: number;
      cache_creation_input_tokens: number;
    };
  }) {
    return {
      type: "assistant" as const,
      parent_tool_use_id: null,
      uuid: randomUUID(),
      session_id: "test-session",
      message: {
        model: overrides.model,
        content: [{ type: "text", text: "hello" }],
        usage: overrides.usage ?? {
          input_tokens: 100,
          output_tokens: 50,
          cache_read_input_tokens: 20,
          cache_creation_input_tokens: 10,
        },
      },
    };
  }

  function createResultMessageWithModel(overrides: {
    modelUsage: Record<
      string,
      {
        inputTokens: number;
        outputTokens: number;
        cacheReadInputTokens: number;
        cacheCreationInputTokens: number;
        webSearchRequests: number;
        costUSD: number;
        contextWindow: number;
        maxOutputTokens: number;
      }
    >;
  }) {
    return {
      type: "result" as const,
      subtype: "success" as const,
      stop_reason: "end_turn",
      is_error: false,
      result: "",
      errors: [],
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0.01,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: overrides.modelUsage,
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
    };
  }

  function createStreamEvent(
    eventType: "message_start" | "message_delta",
    payload: Record<string, unknown>,
    parentToolUseId: string | null = null,
  ) {
    return {
      type: "stream_event" as const,
      parent_tool_use_id: parentToolUseId,
      uuid: randomUUID(),
      session_id: "test-session",
      event:
        eventType === "message_start"
          ? { type: "message_start" as const, message: payload }
          : { type: "message_delta" as const, ...payload },
    };
  }

  function createMockAgentWithCapture() {
    const updates: any[] = [];
    const mockClient = {
      sessionUpdate: async (notification: any) => {
        updates.push(notification);
      },
    } as unknown as AgentSideConnection;
    const agent = new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
    return { agent, updates };
  }

  function injectSession(agent: ClaudeAcpAgent, messages: any[]) {
    const input = new Pushable<any>();
    async function* messageGenerator() {
      // Wait for the prompt to push its user message so we can replay it
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* messages;
    }
    agent.sessions["test-session"] = {
      query: messageGenerator() as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: {
        currentModeId: "default",
        availableModes: [],
      },
      models: {
        currentModelId: "default",
        availableModels: [],
      },
      modelInfos: [],
      settingsManager: {} as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
  }

  it("used sums all token types as post-turn context occupancy proxy", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage({
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: 1000,
          output_tokens: 500,
          cache_read_input_tokens: 200,
          cache_creation_input_tokens: 100,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 1000,
            outputTokens: 500,
            cacheReadInputTokens: 200,
            cacheCreationInputTokens: 100,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // used = input(1000) + output(500) + cache_read(200) + cache_creation(100) = 1800
    expect(usageUpdate.update.used).toBe(1800);
  });

  it("coerces null input/output tokens so wire `used` is never null", async () => {
    // Synthetic or third-party-backend stream events have been observed
    // emitting input_tokens/output_tokens as null. Without coercion the
    // snapshot leaks NaN into totalTokens(), and JSON.stringify(NaN) === "null"
    // produces a malformed `used: null` that schema-validating ACP clients reject.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage({
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: null,
          output_tokens: null,
          cache_read_input_tokens: 200,
          cache_creation_input_tokens: 100,
        } as unknown as {
          input_tokens: number;
          output_tokens: number;
          cache_read_input_tokens: number;
          cache_creation_input_tokens: number;
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 0,
            outputTokens: 0,
            cacheReadInputTokens: 200,
            cacheCreationInputTokens: 100,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates.length).toBeGreaterThan(0);
    for (const u of usageUpdates) {
      expect(u.update.used).not.toBeNull();
      expect(Number.isFinite(u.update.used)).toBe(true);
      // Round-trip through JSON to catch the NaN -> "null" serialization bug.
      const wire = JSON.parse(JSON.stringify(u.update));
      expect(wire.used).not.toBeNull();
      expect(typeof wire.used).toBe("number");
    }
  });

  it("stream_event message_start emits usage_update before result", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: 1000,
          output_tokens: 500,
          cache_read_input_tokens: 200,
          cache_creation_input_tokens: 100,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 1000,
            outputTokens: 500,
            cacheReadInputTokens: 200,
            cacheCreationInputTokens: 100,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    expect(usageUpdates[0].update.used).toBe(1800);
    // First prompt of a session, no engine read and no prior result: the window
    // is UNKNOWN and reported as 0 — never the 200k default (brick 4f3fa88c).
    expect(usageUpdates[0].update.size).toBe(0);
    expect(usageUpdates[0].update.cost).toBeUndefined();
    expect(usageUpdates[1].update.used).toBe(1800);
    expect(usageUpdates[1].update.size).toBe(1000000);
    expect(usageUpdates[1].update.cost).toBeDefined();
  });

  it("stream_event message_delta patches previous snapshot", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: 1000,
          output_tokens: 0,
          cache_read_input_tokens: 200,
          cache_creation_input_tokens: 100,
        },
      }),
      createStreamEvent("message_delta", {
        usage: { output_tokens: 500 },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 1000,
            outputTokens: 500,
            cacheReadInputTokens: 200,
            cacheCreationInputTokens: 100,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(3);
    expect(usageUpdates[0].update.used).toBe(1300);
    expect(usageUpdates[0].update.cost).toBeUndefined();
    expect(usageUpdates[1].update.used).toBe(1800);
    expect(usageUpdates[1].update.cost).toBeUndefined();
    expect(usageUpdates[2].update.used).toBe(1800);
    expect(usageUpdates[2].update.cost).toBeDefined();
  });

  it("mid-stream size is inferred from a 1M model name before the first result", async () => {
    // On the very first prompt there is no learned context window yet, so the
    // mid-stream update would otherwise fall back to 200k. A "-1m" suffix in
    // the SDK model ID is enough signal to emit 1_000_000 up front.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-6-1m",
        usage: {
          input_tokens: 2000,
          output_tokens: 1000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-6-1m": {
            inputTokens: 2000,
            outputTokens: 1000,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    // The heuristic still seeds the internal window, but a guess is never REPORTED:
    // unconfirmed ⇒ 0 until the result confirms it (brick 4f3fa88c).
    expect(usageUpdates[0].update.size).toBe(0);
    expect(usageUpdates[1].update.size).toBe(1000000);
  });

  it("mid-stream size is 1M for a Fable turn from the first update (brick ef7be3f5)", async () => {
    // REGRESSION (specimen d5f2c995): the bundled Claude Code binary now
    // natively surfaces the concrete `claude-fable-5` id, which `message_start`
    // reports (with no description). Before the fix, the mid-stream re-guess in
    // acp-agent.ts (`inferContextWindowFromModel(model)`) returned null for
    // `claude-fable-5` → the first usage_update advertised the 200k default and
    // only the end-of-turn `result` flipped it to 1M. The agent thus perceived a
    // 200k window for the entire turn and compacted early. This asserts BOTH
    // updates report 1M, so the very first mid-stream update is already correct.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-fable-5",
        usage: {
          input_tokens: 2000,
          output_tokens: 1000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-fable-5": {
            inputTokens: 2000,
            outputTokens: 1000,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    // The crux: the FIRST mid-stream update must never advertise 200k. Without the
    // engine read it is UNKNOWN (0); with it, it is 1M from the first second — the
    // "engine context read" rows below (brick 4f3fa88c).
    expect(usageUpdates[0].update.size).not.toBe(200000);
    expect(usageUpdates[0].update.size).toBe(0);
    expect(usageUpdates[1].update.size).toBe(1000000);
    // Hint-poisoning guard: `session.contextWindowSize` is what acpx persists
    // and round-trips as `contextWindowSizeHint` on resume. It must never dip to
    // 200k during a Fable turn — a single 200k emission would re-seed 200k on the
    // next resume (the exact cascade that recurred on specimen d5f2c995).
    expect(agent.sessions["test-session"].contextWindowSize).toBe(1000000);
  });

  it("duplicate stream_event totals do not re-emit usage_update", async () => {
    // A message_delta whose cumulative totals match the prior snapshot should
    // not trigger a duplicate usage_update — only the result adds cost on top.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: 1000,
          output_tokens: 500,
          cache_read_input_tokens: 200,
          cache_creation_input_tokens: 100,
        },
      }),
      createStreamEvent("message_delta", {
        usage: { output_tokens: 500 },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 1000,
            outputTokens: 500,
            cacheReadInputTokens: 200,
            cacheCreationInputTokens: 100,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    expect(usageUpdates[0].update.used).toBe(1800);
    expect(usageUpdates[0].update.cost).toBeUndefined();
    expect(usageUpdates[1].update.used).toBe(1800);
    expect(usageUpdates[1].update.cost).toBeDefined();
  });

  it("mid-stream size uses the session's learned context window", async () => {
    // Session state persists the model's context window across prompts, so a
    // mid-stream update in a later prompt reports the real size immediately
    // instead of snapping back to the 200k default before the result arrives.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: 2000,
          output_tokens: 1000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 2000,
            outputTokens: 1000,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);
    // Simulate a prior prompt having learned (confirmed) the 1M window for this model.
    agent.sessions["test-session"].contextWindowSize = 1000000;
    agent.sessions["test-session"].contextWindowConfirmed = true;

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    expect(usageUpdates[0].update.size).toBe(1000000);
    expect(usageUpdates[1].update.size).toBe(1000000);
  });

  it("switching to a 1M model seeds the context window from the heuristic", async () => {
    // The heuristic runs at config-change time so mid-stream updates in the
    // next prompt already report 1M — without waiting for message_start or
    // the next `result` to correct us.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-6-1m",
        usage: {
          input_tokens: 2000,
          output_tokens: 1000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-6-1m": {
            inputTokens: 2000,
            outputTokens: 1000,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);
    const session = agent.sessions["test-session"];
    expect(session.contextWindowSize).toBe(200000);

    await (agent as any).applyConfigOptionValue(
      "test-session",
      session,
      "model",
      "claude-opus-4-6-1m",
    );
    expect(session.contextWindowSize).toBe(1000000);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    // The heuristic still seeds the internal window, but a guess is never REPORTED:
    // unconfirmed ⇒ 0 until the result confirms it (brick 4f3fa88c).
    expect(usageUpdates[0].update.size).toBe(0);
    expect(usageUpdates[1].update.size).toBe(1000000);
  });

  it("switching to the 1M-context `default` model seeds 1M from its description", async () => {
    // Regression for W13-12: the box-default `default` model is "Opus 5 with
    // 1M context" but shares the base API id `claude-opus-5` with plain `opus`
    // (200k). The model id alone can't tell them apart, so the heuristic reads
    // the model menu's description to seed 1M at model-switch time — no 200k
    // flash until the next `result`.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        // Both `opus` and `default` report this same base id on the wire.
        model: "claude-opus-5",
        usage: {
          input_tokens: 2000,
          output_tokens: 1000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-5": {
            inputTokens: 2000,
            outputTokens: 1000,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);
    const session = agent.sessions["test-session"];
    // The `default` model's ModelInfo carries the 1M-context description; plain
    // `opus`'s does not.
    session.modelInfos = [
      {
        value: "default",
        displayName: "Default (recommended)",
        description: "Opus 5 with 1M context · Best for everyday, complex tasks",
      },
      { value: "opus", displayName: "Opus", description: "Opus" },
    ];
    // Start on plain `opus` (200k) so switching *to* `default` exercises the
    // window reset (a no-op same-model switch would skip it).
    session.models = { currentModelId: "opus", availableModels: [] } as any;
    session.contextWindowSize = 200000;
    expect(session.contextWindowSize).toBe(200000);

    await (agent as any).applyConfigOptionValue("test-session", session, "model", "default");
    expect(session.contextWindowSize).toBe(1000000);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    // The heuristic still seeds the internal window, but a guess is never REPORTED:
    // unconfirmed ⇒ 0 until the result confirms it (brick 4f3fa88c).
    expect(usageUpdates[0].update.size).toBe(0);
    expect(usageUpdates[1].update.size).toBe(1000000);
  });

  it("switching to plain `opus` stays at 200k (shares base id with `default`)", async () => {
    // The other half of the W13-12 crux: `opus` is the same base Opus, but its
    // description ("Opus") has no "1M context", so the heuristic must NOT
    // flag it — it resets to the 200k default even coming from a 1M model.
    const { agent } = createMockAgentWithCapture();
    injectSession(agent, [{ type: "system", subtype: "session_state_changed", state: "idle" }]);
    const session = agent.sessions["test-session"];
    session.modelInfos = [
      {
        value: "default",
        displayName: "Default (recommended)",
        description: "Opus 5 with 1M context · Best for everyday, complex tasks",
      },
      { value: "opus", displayName: "Opus", description: "Opus" },
    ];
    // Pretend a prior 1M model was active so the reset to 200k is observable.
    session.contextWindowSize = 1000000;
    session.models = { currentModelId: "default", availableModels: [] } as any;

    await (agent as any).applyConfigOptionValue("test-session", session, "model", "opus");
    expect(session.contextWindowSize).toBe(200000);
  });

  it("switching to the restored-hint model re-applies the restored 1M window (fix A model-aware)", async () => {
    // Brick 92a994a0: the reported bug's real cause. On resume the adapter
    // seeded 1M for `opus` from the round-tripped hint, but advertises the box
    // `default` first; acpx then replays the pinned `opus`. Without the
    // model-aware restore, that switch resets to opus's heuristic (200k),
    // clobbering the restored 1M before the first post-resume usage_update.
    const { agent } = createMockAgentWithCapture();
    injectSession(agent, [{ type: "system", subtype: "session_state_changed", state: "idle" }]);
    const session = agent.sessions["test-session"];
    session.modelInfos = [
      { value: "default", displayName: "Default", description: "Opus 5 with 1M context" },
      { value: "opus", displayName: "Opus", description: "Opus" },
    ];
    session.restoredContextWindow = { size: 1000000, modelId: "opus" };
    session.contextWindowSize = 1000000;
    session.models = { currentModelId: "default", availableModels: [] } as any;

    await (agent as any).applyConfigOptionValue("test-session", session, "model", "opus");
    // Restored (not the 200k opus heuristic) because the switch lands on the
    // hint's tagged model.
    expect(session.contextWindowSize).toBe(1000000);
  });

  it("switching to a model that is NOT the restored one falls back to the heuristic (fix A)", async () => {
    // The restored window is model-scoped: switching to a different model must
    // not carry it forward — the heuristic governs the new model.
    const { agent } = createMockAgentWithCapture();
    injectSession(agent, [{ type: "system", subtype: "session_state_changed", state: "idle" }]);
    const session = agent.sessions["test-session"];
    session.modelInfos = [{ value: "sonnet", displayName: "Sonnet", description: "Balanced" }];
    session.restoredContextWindow = { size: 1000000, modelId: "opus" };
    session.contextWindowSize = 1000000;
    session.models = { currentModelId: "opus", availableModels: [] } as any;

    await (agent as any).applyConfigOptionValue("test-session", session, "model", "sonnet");
    expect(session.contextWindowSize).toBe(200000);
  });

  it("result with no matching modelUsage preserves the learned window", async () => {
    // A turn whose `result.modelUsage` doesn't contain the current top-level
    // model (e.g. no top-level assistant message, or only a subagent ran) must
    // not clobber the window learned on a prior turn — otherwise the next
    // prompt's mid-stream updates regress to the 200k default.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createResultMessageWithModel({
        modelUsage: {
          "claude-haiku-4-5-20251001": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.001,
            contextWindow: 200000,
            maxOutputTokens: 8192,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);
    const session = agent.sessions["test-session"];
    session.contextWindowSize = 1000000;

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    expect(session.contextWindowSize).toBe(1000000);
    // The emit itself falls back to session.contextWindowSize, which is
    // unchanged from the learned value.
    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    // No lastAssistantTotalUsage was set (no top-level assistant / stream
    // event), so the result branch skips its emit entirely.
    expect(usageUpdates).toHaveLength(0);
  });

  it("switching the session's model invalidates the learned context window", async () => {
    // When the user switches models mid-session, the window learned for the
    // previous model would otherwise persist into the next prompt's first
    // mid-stream update. applyConfigOptionValue should reset it so the next
    // turn's first update falls back to the heuristic (here: 200k default).
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-sonnet-4-6",
        usage: {
          input_tokens: 1000,
          output_tokens: 500,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-sonnet-4-6": {
            inputTokens: 1000,
            outputTokens: 500,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 200000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);
    const session = agent.sessions["test-session"];
    session.contextWindowSize = 1000000;
    session.models = { ...session.models, currentModelId: "claude-opus-4-6-1m" };

    // User flips the selector to a 200k model.
    await (agent as any).applyConfigOptionValue(
      "test-session",
      session,
      "model",
      "claude-sonnet-4-6",
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(2);
    // After the switch the old window is UNKNOWN (0) until the result confirms 200k.
    expect(usageUpdates[0].update.size).toBe(0);
    expect(usageUpdates[1].update.size).toBe(200000);
  });

  it("non-usage stream events do not re-emit usage_update", async () => {
    // content_block_* and message_stop carry no usage fields; they must not
    // trigger duplicate emits between the real message_start / message_delta
    // / result updates.
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent("message_start", {
        model: "claude-opus-4-20250514",
        usage: {
          input_tokens: 1000,
          output_tokens: 0,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      {
        type: "stream_event" as const,
        parent_tool_use_id: null,
        uuid: randomUUID(),
        session_id: "test-session",
        event: { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      },
      {
        type: "stream_event" as const,
        parent_tool_use_id: null,
        uuid: randomUUID(),
        session_id: "test-session",
        event: { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hi" } },
      },
      {
        type: "stream_event" as const,
        parent_tool_use_id: null,
        uuid: randomUUID(),
        session_id: "test-session",
        event: { type: "content_block_stop", index: 0 },
      },
      createStreamEvent("message_delta", {
        usage: { output_tokens: 200 },
      }),
      {
        type: "stream_event" as const,
        parent_tool_use_id: null,
        uuid: randomUUID(),
        session_id: "test-session",
        event: { type: "message_stop" },
      },
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 1000,
            outputTokens: 200,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    // Exactly three: message_start (1000), message_delta (1200), result (1200 + cost).
    expect(usageUpdates).toHaveLength(3);
    expect(usageUpdates[0].update.used).toBe(1000);
    expect(usageUpdates[1].update.used).toBe(1200);
    expect(usageUpdates[2].update.used).toBe(1200);
    expect(usageUpdates[2].update.cost).toBeDefined();
  });

  it("subagent stream_event does not emit usage_update", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createStreamEvent(
        "message_start",
        {
          model: "claude-haiku-4-5-20251001",
          usage: {
            input_tokens: 500,
            output_tokens: 100,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
        },
        "tool_use_123",
      ),
      createResultMessageWithModel({
        modelUsage: {
          "claude-haiku-4-5-20251001": {
            inputTokens: 500,
            outputTokens: 100,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.001,
            contextWindow: 200000,
            maxOutputTokens: 8192,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdates = updates.filter((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdates).toHaveLength(0);
  });

  it("size reflects the current model's context window, not min across all", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage({ model: "claude-opus-4-20250514" }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 20,
            cacheCreationInputTokens: 10,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
          "claude-sonnet-4-20250514": {
            inputTokens: 50,
            outputTokens: 25,
            cacheReadInputTokens: 10,
            cacheCreationInputTokens: 5,
            webSearchRequests: 0,
            costUSD: 0.005,
            contextWindow: 200000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // size should be 1000000 (Opus), not 200000 (min of both)
    expect(usageUpdate.update.size).toBe(1000000);
  });

  it("after model switch, size updates to the new model's window", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    // Simulate: assistant on Sonnet with both models in modelUsage
    injectSession(agent, [
      createAssistantMessage({ model: "claude-sonnet-4-20250514" }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 20,
            cacheCreationInputTokens: 10,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
          "claude-sonnet-4-20250514": {
            inputTokens: 50,
            outputTokens: 25,
            cacheReadInputTokens: 10,
            cacheCreationInputTokens: 5,
            webSearchRequests: 0,
            costUSD: 0.005,
            contextWindow: 200000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // size should be 200000 (Sonnet - the current model)
    expect(usageUpdate.update.size).toBe(200000);
  });

  it("after switching back to original model, size returns to original window", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    // Last assistant message is Opus again
    injectSession(agent, [
      createAssistantMessage({ model: "claude-sonnet-4-20250514" }),
      createAssistantMessage({ model: "claude-opus-4-20250514" }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 200,
            outputTokens: 100,
            cacheReadInputTokens: 40,
            cacheCreationInputTokens: 20,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
          "claude-sonnet-4-20250514": {
            inputTokens: 50,
            outputTokens: 25,
            cacheReadInputTokens: 10,
            cacheCreationInputTokens: 5,
            webSearchRequests: 0,
            costUSD: 0.005,
            contextWindow: 200000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // size should be 1000000 (Opus - switched back)
    expect(usageUpdate.update.size).toBe(1000000);
  });

  it("subagent assistant messages do not affect size (top-level model is used)", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    // Top-level assistant on Opus, then subagent on Haiku (parent_tool_use_id set)
    injectSession(agent, [
      createAssistantMessage({ model: "claude-opus-4-20250514" }),
      {
        type: "assistant" as const,
        parent_tool_use_id: "tool_use_123",
        uuid: randomUUID(),
        session_id: "test-session",
        message: {
          model: "claude-haiku-4-5-20251001",
          content: [{ type: "text", text: "subagent response" }],
          usage: {
            input_tokens: 50,
            output_tokens: 25,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
        },
      },
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 20,
            cacheCreationInputTokens: 10,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
          "claude-haiku-4-5-20251001": {
            inputTokens: 50,
            outputTokens: 25,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.001,
            contextWindow: 200000,
            maxOutputTokens: 8192,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // size should be 1000000 (Opus - the top-level model), NOT 200000 (Haiku subagent)
    expect(usageUpdate.update.size).toBe(1000000);
  });

  it("prefix-matches when assistant model has date suffix but modelUsage key does not", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    // The API response has the full versioned model ID on assistant messages,
    // but the SDK's streaming path may key modelUsage by the shorter alias.
    injectSession(agent, [
      createAssistantMessage({ model: "claude-opus-4-6-20250514" }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-6": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 20,
            cacheCreationInputTokens: 10,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // Should match via prefix: "claude-opus-4-6-20250514".startsWith("claude-opus-4-6")
    expect(usageUpdate.update.size).toBe(1000000);
  });

  it("prefix-matches when modelUsage key has date suffix but assistant model does not", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage({ model: "claude-opus-4-6" }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-6-20250514": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 20,
            cacheCreationInputTokens: 10,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    expect(usageUpdate.update.size).toBe(1000000);
  });

  it("synthetic assistant messages do not override lastAssistantModel", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    // Real assistant on Opus, then a synthetic message (e.g. from /compact)
    injectSession(agent, [
      createAssistantMessage({ model: "claude-opus-4-20250514" }),
      {
        type: "assistant" as const,
        parent_tool_use_id: null,
        uuid: randomUUID(),
        session_id: "test-session",
        message: {
          model: "<synthetic>",
          content: [{ type: "text", text: "compacted" }],
          usage: {
            input_tokens: 0,
            output_tokens: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
        },
      },
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-4-20250514": {
            inputTokens: 100,
            outputTokens: 50,
            cacheReadInputTokens: 20,
            cacheCreationInputTokens: 10,
            webSearchRequests: 0,
            costUSD: 0.01,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // size should be 1000000 (Opus), not 200000 (the fallback if <synthetic> overrode the model)
    expect(usageUpdate.update.size).toBe(1000000);
  });

  describe("engine context read — window and compaction point from the engine (brick 4f3fa88c)", () => {
    // Shapes as MEASURED on the engine (MEASUREMENT-ENGINE.md, 2026-10-07): 1M carries a
    // buffer row, every 200k model does NOT — only autoCompactThreshold.
    const ENGINE_1M = {
      maxTokens: 1000000,
      totalTokens: 0,
      autoCompactThreshold: 967000,
      isAutoCompactEnabled: true,
      categories: [
        { name: "Autocompact buffer", kind: "buffer" as const, tokens: 33000, color: "" },
        { name: "Free space", kind: "free" as const, tokens: 967000, color: "" },
      ],
    };
    const ENGINE_200K = {
      maxTokens: 200000,
      totalTokens: 0,
      autoCompactThreshold: 167000,
      isAutoCompactEnabled: true,
      categories: [{ name: "Free space", kind: "free" as const, tokens: 200000, color: "" }],
    };
    const opusTurn = () => [
      createStreamEvent("message_start", {
        model: "claude-opus-5-5",
        usage: {
          input_tokens: 2000,
          output_tokens: 1000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      }),
      createResultMessageWithModel({
        modelUsage: {
          "claude-opus-5-5": {
            inputTokens: 2000,
            outputTokens: 1000,
            cacheReadInputTokens: 0,
            cacheCreationInputTokens: 0,
            webSearchRequests: 0,
            costUSD: 0.02,
            contextWindow: 1000000,
            maxOutputTokens: 16384,
          },
        },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ];
    function withEngine(agent: ClaudeAcpAgent, read: () => Promise<unknown>) {
      const q = agent.sessions["test-session"].query as any;
      q.getContextUsage = vi.fn(read);
      return q.getContextUsage as ReturnType<typeof vi.fn>;
    }
    const usageOf = (updates: any[]) =>
      updates
        .filter((u: any) => u.update?.sessionUpdate === "usage_update")
        .map((u: any) => u.update);

    it("reads autoCompactThreshold; a 200k report has no buffer row and still yields 167,000", () => {
      expect(engineContextFromUsage(ENGINE_1M)).toEqual({ window: 1000000, compactAt: 967000 });
      expect(engineContextFromUsage(ENGINE_200K)).toEqual({ window: 200000, compactAt: 167000 });
    });

    it("falls back to window − buffer row only when the threshold is absent", () => {
      expect(engineContextFromUsage({ ...ENGINE_1M, autoCompactThreshold: undefined })).toEqual({
        window: 1000000,
        compactAt: 967000,
      });
      expect(engineContextFromUsage({ ...ENGINE_200K, autoCompactThreshold: undefined })).toEqual({
        window: 200000,
        compactAt: null,
      });
    });

    it("auto-compaction off ⇒ no compaction point; no window ⇒ nothing confirmed", () => {
      expect(engineContextFromUsage({ ...ENGINE_1M, isAutoCompactEnabled: false })).toEqual({
        window: 1000000,
        compactAt: null,
      });
      expect(engineContextFromUsage({ ...ENGINE_1M, maxTokens: 0 })).toBeUndefined();
    });

    it("the session-start read reports the true window and compaction point BEFORE any turn, and every later update carries them", async () => {
      const { agent, updates } = createMockAgentWithCapture();
      injectSession(agent, opusTurn());
      const read = withEngine(agent, async () => ENGINE_1M);

      await (agent as any).sendEngineContextUpdate("test-session");
      const [start] = usageOf(updates);
      expect(start).toEqual({
        sessionUpdate: "usage_update",
        used: 0,
        size: 1000000,
        _meta: { [CONTEXT_COMPACTION_META_KEY]: { atTokens: 967000 } },
      });

      await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "go" }] });
      // brick 063fa47d: the engine WAS asked again (message_start + result) — an unchanged
      // answer sends nothing, so still exactly start + message_start + result.
      expect(read).toHaveBeenCalledTimes(3);
      const all = usageOf(updates);
      expect(all).toHaveLength(3);
      for (const update of all) {
        expect(update.size).toBe(1000000);
        expect(update._meta?.[CONTEXT_COMPACTION_META_KEY]).toEqual({ atTokens: 967000 });
      }
    });

    it("a 200k engine reports 200,000 and compaction at 167,000", async () => {
      const { agent, updates } = createMockAgentWithCapture();
      injectSession(agent, []);
      withEngine(agent, async () => ENGINE_200K);
      await (agent as any).sendEngineContextUpdate("test-session");
      expect(usageOf(updates)).toEqual([
        {
          sessionUpdate: "usage_update",
          used: 0,
          size: 200000,
          _meta: { [CONTEXT_COMPACTION_META_KEY]: { atTokens: 167000 } },
        },
      ]);
    });

    it("unknown window ⇒ size 0 and no compaction point until something confirms it", async () => {
      const { agent, updates } = createMockAgentWithCapture();
      injectSession(agent, opusTurn());
      await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "go" }] });
      const [midStream, result] = usageOf(updates);
      expect(midStream.size).toBe(0);
      expect(midStream._meta).toBeUndefined();
      // The result confirms the window; it names no compaction point (only the engine does).
      expect(result.size).toBe(1000000);
      expect(result._meta?.[CONTEXT_COMPACTION_META_KEY]).toBeUndefined();
    });

    it("a failed engine read emits nothing and leaves the window unknown", async () => {
      const { agent, updates } = createMockAgentWithCapture();
      injectSession(agent, opusTurn());
      withEngine(agent, async () => {
        throw new Error("control request failed");
      });
      await (agent as any).sendEngineContextUpdate("test-session");
      expect(usageOf(updates)).toEqual([]);
      expect(agent.sessions["test-session"].contextWindowConfirmed).not.toBe(true);
    });

    it("a model switch forgets the engine reading and asks the engine again", async () => {
      const { agent, updates } = createMockAgentWithCapture();
      injectSession(agent, []);
      const read = withEngine(agent, async () => ENGINE_1M);
      await (agent as any).sendEngineContextUpdate("test-session");
      const session = agent.sessions["test-session"];
      expect(session.autoCompactAt).toBe(967000);

      read.mockImplementation(async () => ENGINE_200K);
      session.modelInfos = [{ value: "haiku", displayName: "Haiku", description: "Haiku" }];
      await (agent as any).applyConfigOptionValue("test-session", session, "model", "haiku");
      expect(session.contextWindowConfirmed).toBe(false);
      expect(session.autoCompactAt).toBeUndefined();

      await new Promise((resolve) => setTimeout(resolve, 0));
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(read).toHaveBeenCalledTimes(2);
      const all = usageOf(updates);
      expect(all[all.length - 1]).toEqual({
        sessionUpdate: "usage_update",
        used: 0,
        size: 200000,
        _meta: { [CONTEXT_COMPACTION_META_KEY]: { atTokens: 167000 } },
      });
    });

    describe("the point moves after start — re-read and report on change (brick 063fa47d)", () => {
      // MEASURED (063fa47d MEASUREMENT.md, CC 2.1.334, sub10, opus-5-5): 1,000,000 / 967,000
      // at process start, 400,000 / 367,000 from the first request on; modelUsage stays 1M.
      const ENGINE_LOWERED = {
        ...ENGINE_1M,
        maxTokens: 400000,
        autoCompactThreshold: 367000,
        categories: [
          { name: "Autocompact buffer", kind: "buffer" as const, tokens: 33000, color: "" },
        ],
      };
      const point = (update: any) => update._meta?.[CONTEXT_COMPACTION_META_KEY]?.atTokens;
      /** Answers `first` to the session-start read, `then` to every later one. */
      function engineThen(agent: ClaudeAcpAgent, first: unknown, then: () => Promise<unknown>) {
        let calls = 0;
        return withEngine(agent, async () => (++calls === 1 ? first : then()));
      }
      const prompt = (agent: ClaudeAcpAgent) =>
        agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "go" }] });

      it("a point that drops after the first request sends exactly one update with the new point, and the turn ends on it", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, opusTurn());
        engineThen(agent, ENGINE_1M, async () => ENGINE_LOWERED);
        await (agent as any).sendEngineContextUpdate("test-session");
        await prompt(agent);

        const all = usageOf(updates);
        const reread = all.filter((u: any) => u.cost === undefined && point(u) === 367000);
        expect(reread).toHaveLength(1);
        expect(reread[0]).toMatchObject({ size: 400000 });
        // Every update after the drop carries the new point — including the result's,
        // whose modelUsage says 1,000,000 (the contextFromEngine guard).
        const firstDrop = all.findIndex((u: any) => point(u) === 367000);
        for (const update of all.slice(firstDrop)) {
          expect(update.size).toBe(400000);
          expect(point(update)).toBe(367000);
        }
        expect(agent.sessions["test-session"].contextWindowSize).toBe(400000);
      });

      it("NEGATIVE for the contextFromEngine guard: an engine-read 400k window is not overwritten by modelUsage 1M", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, opusTurn());
        withEngine(agent, async () => ENGINE_LOWERED);
        await (agent as any).sendEngineContextUpdate("test-session");
        await prompt(agent);
        // A flip to 1M and back would show as a 1M update here.
        expect(usageOf(updates).map((u: any) => u.size)).toEqual([400000, 400000, 400000]);
      });

      it("a later RAISE is reported too", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, opusTurn());
        engineThen(agent, ENGINE_LOWERED, async () => ENGINE_1M);
        await (agent as any).sendEngineContextUpdate("test-session");
        await prompt(agent);
        const all = usageOf(updates);
        expect(all.filter((u: any) => u.cost === undefined && point(u) === 967000)).toHaveLength(1);
        expect(all[all.length - 1]).toMatchObject({ size: 1000000 });
        expect(point(all[all.length - 1])).toBe(967000);
      });

      it("the lowering is learned MID-turn, from message_start alone (a turn with no result)", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, [
          createStreamEvent("message_start", {
            model: "claude-opus-5-5",
            usage: {
              input_tokens: 5,
              output_tokens: 0,
              cache_read_input_tokens: 0,
              cache_creation_input_tokens: 0,
            },
          }),
          { type: "system", subtype: "session_state_changed", state: "idle" },
        ]);
        engineThen(agent, ENGINE_1M, async () => ENGINE_LOWERED);
        await (agent as any).sendEngineContextUpdate("test-session");
        await prompt(agent);
        const all = usageOf(updates);
        expect(point(all[all.length - 1])).toBe(367000);
      });

      it("a compact_boundary triggers a re-read", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, [
          { type: "system", subtype: "compact_boundary", session_id: "test-session" },
          { type: "system", subtype: "session_state_changed", state: "idle" },
        ]);
        engineThen(agent, ENGINE_LOWERED, async () => ENGINE_1M);
        await (agent as any).sendEngineContextUpdate("test-session");
        await prompt(agent);
        const all = usageOf(updates);
        expect(point(all[all.length - 1])).toBe(967000);
      });

      it("a FAILED re-read reports unknown (size 0, no point) — never the engine's last value", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, opusTurn());
        engineThen(agent, ENGINE_LOWERED, async () => {
          throw new Error("control request failed");
        });
        await (agent as any).sendEngineContextUpdate("test-session");
        await prompt(agent);
        const all = usageOf(updates);
        const firstUnknown = all.findIndex((u: any) => u.size === 0);
        expect(firstUnknown).toBeGreaterThan(0);
        for (const update of all.slice(firstUnknown)) {
          expect(update.size).toBe(0);
          expect(update._meta?.[CONTEXT_COMPACTION_META_KEY]).toBeUndefined();
        }
      });

      it("a HUNG re-read times out, cannot wedge the turn's end, and reports unknown", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, opusTurn());
        agent.engineRereadTimeoutMs = 20;
        engineThen(agent, ENGINE_LOWERED, () => new Promise(() => {}));
        await (agent as any).sendEngineContextUpdate("test-session");
        const response = await prompt(agent);
        expect(response.stopReason).toBe("end_turn");
        const all = usageOf(updates);
        expect(all[all.length - 1].size).toBe(0);
        expect(point(all[all.length - 1])).toBeUndefined();
      });

      it("a session the engine never answered keeps the result's window: a failed re-read retracts nothing", async () => {
        const { agent, updates } = createMockAgentWithCapture();
        injectSession(agent, opusTurn());
        withEngine(agent, async () => {
          throw new Error("control request failed");
        });
        await prompt(agent);
        const all = usageOf(updates);
        // The mid-stream update before the result is size 0 (not confirmed yet) — that is
        // not a retraction. Once the result confirmed 1M, no later update may drop it.
        const confirmed = all.findIndex((u: any) => u.size === 1000000);
        expect(confirmed).toBeGreaterThanOrEqual(0);
        expect(all.slice(confirmed).map((u: any) => u.size)).toEqual(
          all.slice(confirmed).map(() => 1000000),
        );
      });
    });
  });
});

describe("emitRawSDKMessages", () => {
  function createMockAgentWithExtNotification() {
    const updates: any[] = [];
    const extNotifications: { method: string; params: any }[] = [];
    const mockClient = {
      sessionUpdate: async (notification: any) => {
        updates.push(notification);
      },
      extNotification: async (method: string, params: any) => {
        extNotifications.push({ method, params });
      },
    } as unknown as AgentSideConnection;
    const agent = new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
    return { agent, updates, extNotifications };
  }

  function injectSession(
    agent: ClaudeAcpAgent,
    messages: any[],
    emitRawSDKMessages: boolean | SDKMessageFilter[],
  ) {
    const input = new Pushable<any>();
    async function* messageGenerator() {
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* messages;
    }
    agent.sessions["test-session"] = {
      query: messageGenerator() as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
  }

  function createResultMessage() {
    return {
      type: "result" as const,
      subtype: "success" as const,
      is_error: false,
      result: "",
      errors: [],
      stop_reason: "end_turn" as const,
      cost_usd: 0,
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
    };
  }

  it("emits all raw messages when set to true", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    const systemMsg = {
      type: "system",
      subtype: "status",
      status: "compacting",
      session_id: "test-session",
    };
    injectSession(
      agent,
      [
        systemMsg,
        createResultMessage(),
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      true,
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    // Should have emitted extNotifications for all messages (user replay + system + result + session_state_changed)
    expect(extNotifications.length).toBeGreaterThanOrEqual(3);
    expect(extNotifications.every((n) => n.method === "_claude/sdkMessage")).toBe(true);
  });

  it("does not emit when set to false", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    injectSession(
      agent,
      [
        { type: "system", subtype: "status", status: "compacting", session_id: "test-session" },
        createResultMessage(),
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      false,
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    expect(extNotifications).toHaveLength(0);
  });

  it("emits only messages matching a filter array", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    injectSession(
      agent,
      [
        { type: "system", subtype: "compact_boundary", session_id: "test-session" },
        { type: "system", subtype: "status", status: "compacting", session_id: "test-session" },
        createResultMessage(),
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      [{ type: "system", subtype: "compact_boundary" }],
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    // Only the compact_boundary message should have been emitted
    const sdkMessages = extNotifications.filter((n) => n.method === "_claude/sdkMessage");
    expect(sdkMessages).toHaveLength(1);
    expect(sdkMessages[0].params.sessionId).toBe("test-session");
    expect(sdkMessages[0].params.message.type).toBe("system");
    expect(sdkMessages[0].params.message.subtype).toBe("compact_boundary");
  });

  it("filter without subtype matches all messages of that type", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    injectSession(
      agent,
      [
        { type: "system", subtype: "compact_boundary", session_id: "test-session" },
        { type: "system", subtype: "status", status: "compacting", session_id: "test-session" },
        createResultMessage(),
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      [{ type: "system" }],
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const sdkMessages = extNotifications.filter((n) => n.method === "_claude/sdkMessage");
    // All system messages should match (compact_boundary + status + session_state_changed)
    const systemMessages = sdkMessages.filter((n) => n.params.message.type === "system");
    expect(systemMessages).toHaveLength(3);
  });

  it("supports multiple filters", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    injectSession(
      agent,
      [
        { type: "system", subtype: "compact_boundary", session_id: "test-session" },
        { type: "system", subtype: "status", status: "compacting", session_id: "test-session" },
        createResultMessage(),
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      [{ type: "system", subtype: "compact_boundary" }, { type: "result" }],
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const sdkMessages = extNotifications.filter((n) => n.method === "_claude/sdkMessage");
    expect(sdkMessages).toHaveLength(2);
    expect(sdkMessages[0].params.message.type).toBe("system");
    expect(sdkMessages[0].params.message.subtype).toBe("compact_boundary");
    expect(sdkMessages[1].params.message.type).toBe("result");
  });

  it("filter by origin kind only emits matching results", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    injectSession(
      agent,
      [
        { ...createResultMessage(), origin: { kind: "channel", server: "acp" } },
        { ...createResultMessage(), origin: { kind: "task-notification" } },
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      [{ type: "result", origin: "task-notification" }],
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const sdkMessages = extNotifications.filter((n) => n.method === "_claude/sdkMessage");
    expect(sdkMessages).toHaveLength(1);
    expect(sdkMessages[0].params.message.origin.kind).toBe("task-notification");
  });

  it("filter without origin matches results regardless of origin", async () => {
    const { agent, extNotifications } = createMockAgentWithExtNotification();
    injectSession(
      agent,
      [
        { ...createResultMessage(), origin: { kind: "channel", server: "acp" } },
        { ...createResultMessage(), origin: { kind: "task-notification" } },
        { type: "system", subtype: "session_state_changed", state: "idle" },
      ],
      [{ type: "result" }],
    );

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const sdkMessages = extNotifications.filter((n) => n.method === "_claude/sdkMessage");
    expect(sdkMessages).toHaveLength(2);
  });
});

describe("result origin handling", () => {
  function createMockAgentWithCapture() {
    const updates: any[] = [];
    const mockClient = {
      sessionUpdate: async (notification: any) => {
        updates.push(notification);
      },
    } as unknown as AgentSideConnection;
    const agent = new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
    return { agent, updates };
  }

  function injectSession(agent: ClaudeAcpAgent, messages: any[]) {
    const input = new Pushable<any>();
    async function* messageGenerator() {
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* messages;
    }
    agent.sessions["test-session"] = {
      query: messageGenerator() as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
  }

  function createAssistantMessage() {
    return {
      type: "assistant" as const,
      parent_tool_use_id: null,
      uuid: randomUUID(),
      session_id: "test-session",
      message: {
        model: "claude-sonnet-4-6",
        content: [{ type: "text", text: "hello" }],
        usage: {
          input_tokens: 10,
          output_tokens: 5,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      },
    };
  }

  function createResult(overrides: Record<string, unknown> = {}) {
    return {
      type: "result" as const,
      subtype: "success" as const,
      stop_reason: "end_turn",
      is_error: false,
      result: "",
      errors: [],
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0.01,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
      ...overrides,
    };
  }

  it("forwards origin in usage_update _meta", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage(),
      createResult({ origin: { kind: "channel", server: "acp" } }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "test" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    // A non-error result does not complete the prompt, so no turn-end marker
    // rides beside the origin (brick a147982f A1).
    expect(usageUpdate.update._meta).toEqual({
      "_claude/origin": { kind: "channel", server: "acp" },
    });
  });

  it("carries no lastTurnEndReason in usage_update _meta for a non-error result (A1)", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage(),
      createResult(),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate).toBeDefined();
    expect(usageUpdate.update._meta?.["_claude/lastTurnEndReason"]).toBeUndefined();
    // The reason still reaches the client, on the PromptResponse.
    expect((response as any)._meta["_claude/lastTurnEndReason"]).toBe("end_turn");
  });

  it("task-notification result with max_tokens does not override the user-turn stopReason", async () => {
    const { agent } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage(),
      // User-turn result completes normally
      createResult({ origin: { kind: "channel", server: "acp" } }),
      // Task-notification followup hits max_tokens — must not bleed into the user's stopReason
      createResult({
        stop_reason: "max_tokens",
        origin: { kind: "task-notification" },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("end_turn");
  });

  it("user-prompted result with max_tokens still sets stopReason", async () => {
    const { agent } = createMockAgentWithCapture();
    injectSession(agent, [
      createAssistantMessage(),
      createResult({
        stop_reason: "max_tokens",
        origin: { kind: "channel", server: "acp" },
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "test" }],
    });

    expect(response.stopReason).toBe("max_tokens");
  });
});

describe("memory_recall handling", () => {
  function createMockAgentWithCapture() {
    const updates: any[] = [];
    const mockClient = {
      sessionUpdate: async (notification: any) => {
        updates.push(notification);
      },
    } as unknown as AgentSideConnection;
    const agent = new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
    return { agent, updates };
  }

  function injectSession(agent: ClaudeAcpAgent, messages: any[]) {
    const input = new Pushable<any>();
    async function* messageGenerator() {
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* messages;
    }
    agent.sessions["test-session"] = {
      query: messageGenerator() as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
  }

  function createResult() {
    return {
      type: "result" as const,
      subtype: "success" as const,
      stop_reason: "end_turn",
      is_error: false,
      result: "",
      errors: [],
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
    };
  }

  it("emits a synthetic tool_call for select mode with one location per memory", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    const recallUuid = randomUUID();
    injectSession(agent, [
      {
        type: "system",
        subtype: "memory_recall",
        mode: "select",
        memories: [
          { path: "/Users/test/.claude/memory/user_role.md", scope: "personal" },
          { path: "/Users/test/.claude/memory/feedback_testing.md", scope: "personal" },
          { path: "/Users/test/.claude/team/conventions.md", scope: "team" },
        ],
        uuid: recallUuid,
        session_id: "test-session",
      },
      createResult(),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "hi" }] });

    const toolCall = updates.find((u: any) => u.update?.sessionUpdate === "tool_call");
    expect(toolCall).toBeDefined();
    expect(toolCall.update).toMatchObject({
      sessionUpdate: "tool_call",
      toolCallId: recallUuid,
      title: "Recalled 3 memories",
      kind: "read",
      status: "completed",
      locations: [
        { path: "/Users/test/.claude/memory/user_role.md" },
        { path: "/Users/test/.claude/memory/feedback_testing.md" },
        { path: "/Users/test/.claude/team/conventions.md" },
      ],
      _meta: {
        claudeCode: { toolName: "memory_recall", toolResponse: { mode: "select" } },
      },
    });
    expect(toolCall.update.content).toBeUndefined();
  });

  it("uses singular 'memory' in title when exactly one entry", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      {
        type: "system",
        subtype: "memory_recall",
        mode: "select",
        memories: [{ path: "/Users/test/.claude/memory/user_role.md", scope: "personal" }],
        uuid: randomUUID(),
        session_id: "test-session",
      },
      createResult(),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "hi" }] });

    const toolCall = updates.find((u: any) => u.update?.sessionUpdate === "tool_call");
    expect(toolCall.update.title).toBe("Recalled 1 memory");
  });

  it("emits synthesis content and no locations for synthesize mode", async () => {
    const { agent, updates } = createMockAgentWithCapture();
    injectSession(agent, [
      {
        type: "system",
        subtype: "memory_recall",
        mode: "synthesize",
        memories: [
          {
            path: "<synthesis:/Users/test/.claude/memory>",
            scope: "personal",
            content: "The user prefers terse responses and writes Go.",
          },
        ],
        uuid: randomUUID(),
        session_id: "test-session",
      },
      createResult(),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "hi" }] });

    const toolCall = updates.find((u: any) => u.update?.sessionUpdate === "tool_call");
    expect(toolCall).toBeDefined();
    expect(toolCall.update.title).toBe("Recalled synthesized memory");
    expect(toolCall.update.locations).toBeUndefined();
    expect(toolCall.update.content).toEqual([
      {
        type: "content",
        content: { type: "text", text: "The user prefers terse responses and writes Go." },
      },
    ]);
    expect(toolCall.update._meta.claudeCode.toolResponse).toEqual({ mode: "synthesize" });
  });
});

describe("post-error recovery", () => {
  function createMockAgent() {
    const mockClient = {
      sessionUpdate: async () => {},
    } as unknown as AgentSideConnection;
    return new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
  }

  function createResultMessage(overrides: {
    subtype: "success" | "error_during_execution";
    stop_reason: string | null;
    is_error: boolean;
    result?: string;
    errors?: string[];
  }) {
    return {
      type: "result" as const,
      subtype: overrides.subtype,
      stop_reason: overrides.stop_reason,
      is_error: overrides.is_error,
      result: overrides.result ?? "",
      errors: overrides.errors ?? [],
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
    };
  }

  // Two-turn generator: turn 1 yields the caller-supplied `firstTurn`
  // messages (including a trailing idle that the drain must consume).
  // Turn 2 yields a clean success + idle, used to verify the next prompt
  // sees real messages rather than the stale idle.
  function injectTwoTurnSession(agent: ClaudeAcpAgent, firstTurn: unknown[]) {
    const input = new Pushable<any>();
    const interrupt = vi.fn(async () => {});
    const close = vi.fn();
    async function* messageGenerator() {
      const iter = input[Symbol.asyncIterator]();

      const first = await iter.next();
      if (!first.done && first.value) {
        yield {
          type: "user",
          message: first.value.message,
          parent_tool_use_id: null,
          uuid: first.value.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* firstTurn;

      const second = await iter.next();
      if (!second.done && second.value) {
        yield {
          type: "user",
          message: second.value.message,
          parent_tool_use_id: null,
          uuid: second.value.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield createResultMessage({ subtype: "success", stop_reason: null, is_error: false });
      yield { type: "system", subtype: "session_state_changed", state: "idle" };
    }
    const gen = Object.assign(messageGenerator(), { interrupt, close });
    agent.sessions["test-session"] = {
      query: gen as any,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
    (agent as any).startBackgroundReaderLoop("test-session");
    return { interrupt };
  }

  it("drains a failed turn's trailing idle so the next prompt is not short-circuited", async () => {
    const agent = createMockAgent();
    const { interrupt } = injectTwoTurnSession(agent, [
      createResultMessage({
        subtype: "success",
        stop_reason: "end_turn",
        is_error: true,
        result: "boom",
      }),
      // Trailing idle from the failed turn. Without draining, the next
      // prompt's first query.next() would consume this and short-circuit
      // to end_turn with zero usage (issue #654).
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await expect(
      agent.prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "first" }],
      }),
    ).rejects.toThrow();

    expect(interrupt).toHaveBeenCalled();

    const second = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "second" }],
    });
    expect(second.stopReason).toBe("end_turn");
    expect(second.usage?.inputTokens).toBe(10);
    expect(second.usage?.outputTokens).toBe(5);
  });

  it("cancels all queued pending prompts when a turn errors", async () => {
    const agent = createMockAgent();
    injectTwoTurnSession(agent, [
      createResultMessage({
        subtype: "success",
        stop_reason: "end_turn",
        is_error: true,
        result: "boom",
      }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    // Simulate two prompts already queued behind the running turn. Both
    // resolvers should fire with `true` (cancelled) when the running
    // prompt errors, and the map should be cleared.
    const session = agent.sessions["test-session"];
    let resolveA!: (cancelled: boolean) => void;
    let resolveB!: (cancelled: boolean) => void;
    const pendingA = new Promise<boolean>((r) => (resolveA = r));
    const pendingB = new Promise<boolean>((r) => (resolveB = r));
    session.pendingMessages.set("uuid-a", { resolve: resolveA, order: 0 });
    session.pendingMessages.set("uuid-b", { resolve: resolveB, order: 1 });

    await expect(
      agent.prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "first" }],
      }),
    ).rejects.toThrow();

    await expect(pendingA).resolves.toBe(true);
    await expect(pendingB).resolves.toBe(true);
    expect(session.pendingMessages.size).toBe(0);
  });
});

describe("streamEventToAcpNotifications", () => {
  it("treats `ping` keep-alive events as no-ops without logging to stderr", () => {
    const errors: unknown[][] = [];
    const logger = {
      log: () => {},
      error: (...args: unknown[]) => {
        errors.push(args);
      },
    };
    const pingMessage = {
      type: "stream_event",
      parent_tool_use_id: null,
      uuid: randomUUID(),
      session_id: "test-session",
      // The SDK's typed `BetaRawMessageStreamEvent` union doesn't include
      // `ping`, but the API emits it on the wire and the SDK passes it
      // through. Cast through `unknown` to feed the realistic runtime shape.
      event: { type: "ping" } as unknown,
    } as Parameters<typeof streamEventToAcpNotifications>[0];

    const result = streamEventToAcpNotifications(
      pingMessage,
      "test-session",
      {},
      { sessionUpdate: async () => {} } as unknown as Parameters<
        typeof streamEventToAcpNotifications
      >[3],
      logger,
    );

    expect(result).toEqual([]);
    expect(errors).toEqual([]);
  });
});

// Step 6 (claude-agent-acp): bounded init/resume timeout + heartbeat, turn
// no-activity surfacing, lastTurnEndReason forwarding, and cancel hygiene.
// CONCEPTION §3, §4.3 (Tier 1), §4.6.
describe("reliability surfacing: timeouts + max_tokens + cancel hygiene", () => {
  function createCaptureAgent() {
    const updates: any[] = [];
    const extNotifications: { method: string; params: any }[] = [];
    const mockClient = {
      sessionUpdate: async (notification: any) => {
        updates.push(notification);
      },
      extNotification: async (method: string, params: any) => {
        extNotifications.push({ method, params });
      },
    } as unknown as AgentSideConnection;
    const agent = new ClaudeAcpAgent(mockClient, { log: () => {}, error: () => {} });
    return { agent, updates, extNotifications };
  }

  function baseSessionRecord(query: any, input: Pushable<any>) {
    return {
      query,
      input,
      cancelled: false,
      cwd: "/test",
      sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
      modes: { currentModeId: "default", availableModes: [] },
      models: { currentModelId: "default", availableModels: [] },
      modelInfos: [],
      settingsManager: { dispose: vi.fn() } as any,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      configOptions: [],
      availableOutputStyles: [],
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController: new AbortController(),
      emitRawSDKMessages: false as boolean | SDKMessageFilter[],
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      contextWindowSize: 200000,
      taskState: new Map(),
    };
  }

  // A normal session that replays the user message then yields `messages`.
  function injectMessageSession(agent: ClaudeAcpAgent, messages: any[]) {
    const input = new Pushable<any>();
    async function* gen() {
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      yield* messages;
    }
    const query = Object.assign(gen(), { interrupt: vi.fn(), close: vi.fn() });
    agent.sessions["test-session"] = baseSessionRecord(query, input) as any;
    (agent as any).startBackgroundReaderLoop("test-session");
    return agent.sessions["test-session"]!;
  }

  // A WEDGED session: replays the user message, then `query.next()` never
  // yields again (the incident's hard wedge — the adapter event loop stays
  // alive, only the SDK child is blocked).
  function injectWedgeSession(agent: ClaudeAcpAgent) {
    const input = new Pushable<any>();
    async function* gen() {
      const iter = input[Symbol.asyncIterator]();
      const { value: userMessage, done } = await iter.next();
      if (!done && userMessage) {
        yield {
          type: "user",
          message: userMessage.message,
          parent_tool_use_id: null,
          uuid: userMessage.uuid,
          session_id: "test-session",
          isReplay: true,
        };
      }
      await new Promise(() => {}); // never yields again
    }
    const query = Object.assign(gen(), { interrupt: vi.fn(), close: vi.fn() });
    agent.sessions["test-session"] = baseSessionRecord(query, input) as any;
    (agent as any).startBackgroundReaderLoop("test-session");
    return agent.sessions["test-session"]!;
  }

  function createAssistant() {
    return {
      type: "assistant" as const,
      parent_tool_use_id: null,
      uuid: randomUUID(),
      session_id: "test-session",
      message: {
        model: "claude-sonnet-4-6",
        content: [{ type: "text", text: "hi" }],
        usage: {
          input_tokens: 10,
          output_tokens: 5,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      },
    };
  }

  function createResult(overrides: Record<string, unknown> = {}) {
    return {
      type: "result" as const,
      subtype: "success" as const,
      stop_reason: "end_turn",
      is_error: false,
      result: "",
      errors: [],
      duration_ms: 0,
      duration_api_ms: 0,
      num_turns: 1,
      total_cost_usd: 0.01,
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
      modelUsage: {},
      permission_denials: [],
      uuid: randomUUID(),
      session_id: "test-session",
      ...overrides,
    };
  }

  async function waitFor(pred: () => boolean, timeoutMs = 1000) {
    const start = Date.now();
    while (!pred()) {
      if (Date.now() - start > timeoutMs) throw new Error("waitFor timed out");
      await new Promise((r) => setTimeout(r, 2));
    }
  }

  // ---- (c) lastTurnEndReason forwarding -----------------------------------

  // The non-error reasons below reach the client on the PromptResponse only: a
  // result's usage_update carries the marker solely when that result completes
  // the prompt by error (brick a147982f A1).
  it("(c) forwards max_tokens as lastTurnEndReason on PromptResponse _meta, not on the usage_update", async () => {
    const { agent, updates } = createCaptureAgent();
    injectMessageSession(agent, [
      createAssistant(),
      createResult({ stop_reason: "max_tokens" }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "x" }],
    });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate.update._meta?.[LAST_TURN_END_REASON_META_KEY]).toBeUndefined();
    expect(response.stopReason).toBe("max_tokens");
    expect((response as any)._meta[LAST_TURN_END_REASON_META_KEY]).toBe("max_tokens");
  });

  it("(c) forwards end_turn for a normal turn", async () => {
    const { agent, updates } = createCaptureAgent();
    injectMessageSession(agent, [
      createAssistant(),
      createResult(),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "x" }],
    });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate.update._meta?.[LAST_TURN_END_REASON_META_KEY]).toBeUndefined();
    expect((response as any)._meta[LAST_TURN_END_REASON_META_KEY]).toBe("end_turn");
  });

  it("(c) forwards max_turns for an error_max_turns result", async () => {
    const { agent, updates } = createCaptureAgent();
    injectMessageSession(agent, [
      createAssistant(),
      createResult({ subtype: "error_max_turns", is_error: false, stop_reason: null }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    const response = await agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "x" }],
    });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate.update._meta?.[LAST_TURN_END_REASON_META_KEY]).toBeUndefined();
    expect(response.stopReason).toBe("max_turn_requests");
    expect((response as any)._meta[LAST_TURN_END_REASON_META_KEY]).toBe("max_turns");
  });

  it("(c) forwards error on the usage_update _meta when the turn errors", async () => {
    const { agent, updates } = createCaptureAgent();
    injectMessageSession(agent, [
      createAssistant(),
      createResult({ is_error: true, result: "boom" }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await expect(
      agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "x" }] }),
    ).rejects.toBeDefined();

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate.update._meta[LAST_TURN_END_REASON_META_KEY]).toBe("error");
  });

  it("(c) does NOT set lastTurnEndReason for a task-notification result", async () => {
    const { agent, updates } = createCaptureAgent();
    injectMessageSession(agent, [
      createAssistant(),
      createResult({ origin: { kind: "task-notification" } }),
      { type: "system", subtype: "session_state_changed", state: "idle" },
    ]);

    await agent.prompt({ sessionId: "test-session", prompt: [{ type: "text", text: "x" }] });

    const usageUpdate = updates.find((u: any) => u.update?.sessionUpdate === "usage_update");
    expect(usageUpdate.update._meta?.[LAST_TURN_END_REASON_META_KEY]).toBeUndefined();
  });

  // ---- (d) cancel hygiene (§4.6) ------------------------------------------

  it("(d) cancel unblocks a parked active prompt and clears promptRunning", async () => {
    const { agent } = createCaptureAgent();
    const session = injectWedgeSession(agent);

    const promptP = agent.prompt({
      sessionId: "test-session",
      prompt: [{ type: "text", text: "x" }],
    });

    // Wait until the prompt loop is parked at nextMessage() (wedged).
    await waitFor(() => session.promptRunning === true && session.activePromptResolve !== null);
    expect(session.promptRunning).toBe(true);

    await agent.cancel({ sessionId: "test-session" });

    const response = await promptP;
    expect(response.stopReason).toBe("cancelled");
    expect(session.promptRunning).toBe(false);
    expect(session.query.interrupt).toHaveBeenCalled();
  });

  // ---- (a) bounded init/resume: heartbeat + hard-fail ---------------------

  it("(a) emits resume heartbeats and HARD-FAILS at INIT_HARD_MS with a structured error", async () => {
    vi.useFakeTimers();
    try {
      const { agent, extNotifications } = createCaptureAgent();
      const abort = vi.fn();
      const close = vi.fn();
      // An init promise that never resolves on its own.
      const neverResolves = new Promise<{ ok: true }>(() => {});
      const settled = (agent as any)
        .awaitInitializationBounded(neverResolves, {
          sessionId: "s1",
          isResume: true,
          abort,
          close,
        })
        .then(
          (v: unknown) => ({ value: v }),
          (e: any) => ({ error: e }),
        );

      // First heartbeat lands by RESUME_HEARTBEAT_MS.
      await vi.advanceTimersByTimeAsync(RESUME_HEARTBEAT_MS + 10);
      const beats = extNotifications.filter(
        (n) => n.method === SESSION_STATUS_NOTIFICATION && n.params.phase === "resuming",
      );
      expect(beats.length).toBeGreaterThanOrEqual(1);
      expect(beats[0].params.message).toMatch(/still resuming/);
      expect(beats[0].params.hardLimitMs).toBe(INIT_HARD_MS);

      // Advance to the hard ceiling → structured terminal error.
      await vi.advanceTimersByTimeAsync(INIT_HARD_MS);
      const result: any = await settled;
      expect(result.error).toBeDefined();
      expect(String(result.error.message)).toMatch(/Resume timed out/);
      expect(result.error.data?.["_claude/timeout"]).toBe("init");
      expect(result.error.data?.phase).toBe("resume");
      // Orphaned query is cleaned up so the child process doesn't leak.
      expect(abort).toHaveBeenCalled();
      expect(close).toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("(a) resolves normally and emits no hard-fail when init completes in time", async () => {
    vi.useFakeTimers();
    try {
      const { agent, extNotifications } = createCaptureAgent();
      const initResult = await (agent as any).awaitInitializationBounded(
        Promise.resolve({ ok: true }),
        { sessionId: "s1", isResume: false, abort: vi.fn(), close: vi.fn() },
      );
      expect(initResult).toEqual({ ok: true });
      // No heartbeats yet (resolved before the first 5s tick).
      expect(extNotifications.filter((n) => n.method === SESSION_STATUS_NOTIFICATION)).toHaveLength(
        0,
      );
    } finally {
      vi.useRealTimers();
    }
  });

  // ---- (b) turn no-activity surfacing (surfacing only) --------------------

  it("(b) surfaces turn no-activity ONCE per silent stretch without aborting", async () => {
    vi.useFakeTimers();
    try {
      const { agent, extNotifications } = createCaptureAgent();
      const session = injectWedgeSession(agent);

      const promptP = agent.prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "x" }],
      });
      // Avoid an unhandled rejection if anything throws; we cancel at the end.
      promptP.catch(() => {});

      // Drive the fake clock WELL PAST the threshold (3+ intervals). The adapter
      // event loop is alive during a wedge, so the interval keeps ticking — but
      // the notification must be ONE-SHOT (recurring would reset the server's
      // last_write_at wedge clock and mask the wedge forever).
      await vi.advanceTimersByTimeAsync(WEDGE_DISPLAY_MS * 3 + 100);

      const noActivity = extNotifications.filter(
        (n) => n.method === SESSION_STATUS_NOTIFICATION && n.params.phase === "turn_no_activity",
      );
      expect(noActivity).toHaveLength(1); // one-shot, NOT recurring
      expect(noActivity[0].params.message).toMatch(/no activity for/);
      // SURFACING ONLY: the turn is NOT aborted; promptRunning stays true.
      expect(session.promptRunning).toBe(true);

      // Clean up: cancel unblocks the parked prompt (cancel hygiene).
      await agent.cancel({ sessionId: "test-session" });
      await vi.advanceTimersByTimeAsync(0);
      await promptP;
      expect(session.promptRunning).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  // ---- (e) optional, opt-in Tier-1 self-abort -----------------------------

  it("(e) self-aborts a wedged turn only when ACP_TURN_NOACTIVITY_ABORT_MS is set", async () => {
    vi.useFakeTimers();
    const prev = process.env.ACP_TURN_NOACTIVITY_ABORT_MS;
    process.env.ACP_TURN_NOACTIVITY_ABORT_MS = String(WEDGE_DISPLAY_MS);
    try {
      const { agent } = createCaptureAgent();
      const session = injectWedgeSession(agent);
      const abortController = session.abortController;

      const promptP = agent.prompt({
        sessionId: "test-session",
        prompt: [{ type: "text", text: "x" }],
      });
      const settled = promptP.then(
        (v) => ({ value: v }),
        (e: any) => ({ error: e }),
      );

      await vi.advanceTimersByTimeAsync(WEDGE_DISPLAY_MS + 100);
      await vi.advanceTimersByTimeAsync(0);

      const result: any = await settled;
      expect(result.error).toBeDefined();
      expect(String(result.error.message)).toMatch(/no activity/);
      // teardownSession ran: session removed + aborted + query closed.
      expect(agent.sessions["test-session"]).toBeUndefined();
      expect(abortController.signal.aborted).toBe(true);
      expect(session.query.close).toHaveBeenCalled();
    } finally {
      if (prev === undefined) delete process.env.ACP_TURN_NOACTIVITY_ABORT_MS;
      else process.env.ACP_TURN_NOACTIVITY_ABORT_MS = prev;
      vi.useRealTimers();
    }
  });
});
