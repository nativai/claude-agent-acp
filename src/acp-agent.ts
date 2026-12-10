import {
  Agent,
  AgentSideConnection,
  AuthenticateRequest,
  AuthMethod,
  AvailableCommand,
  CancelNotification,
  ClientCapabilities,
  ForkSessionRequest,
  ForkSessionResponse,
  InitializeRequest,
  InitializeResponse,
  ListSessionsRequest,
  ListSessionsResponse,
  LoadSessionRequest,
  LoadSessionResponse,
  ndJsonStream,
  NewSessionRequest,
  NewSessionResponse,
  PermissionOption,
  PromptRequest,
  PromptResponse,
  ReadTextFileRequest,
  ReadTextFileResponse,
  RequestError,
  ResumeSessionRequest,
  ResumeSessionResponse,
  SessionConfigOption,
  SessionModelState,
  SessionModeState,
  SessionNotification,
  SetSessionConfigOptionRequest,
  SetSessionConfigOptionResponse,
  SetSessionModelRequest,
  SetSessionModelResponse,
  SetSessionModeRequest,
  SetSessionModeResponse,
  CloseSessionRequest,
  CloseSessionResponse,
  DeleteSessionRequest,
  DeleteSessionResponse,
  TerminalHandle,
  TerminalOutputResponse,
  WriteTextFileRequest,
  WriteTextFileResponse,
  StopReason,
} from "@agentclientprotocol/sdk";
import {
  CanUseTool,
  deleteSession,
  getSessionMessages,
  listSessions,
  McpServerConfig,
  ModelInfo,
  ModelUsage,
  Options,
  PermissionMode,
  PermissionUpdate,
  Query,
  query,
  Settings,
  SDKAssistantMessageError,
  SDKControlGetContextUsageResponse,
  SDKMessage,
  SDKMessageOrigin,
  SDKPartialAssistantMessage,
  SDKUserMessage,
  SlashCommand,
} from "@anthropic-ai/claude-agent-sdk";
import { ContentBlockParam } from "@anthropic-ai/sdk/resources";
import { BetaContentBlock, BetaRawContentBlockDelta } from "@anthropic-ai/sdk/resources/beta.mjs";
import { randomUUID } from "node:crypto";
import * as os from "node:os";
import * as path from "node:path";
import packageJson from "../package.json" with { type: "json" };
import { SettingsManager } from "./settings.js";
import { appendControlProjectMemory } from "./control-project-memory.js";
import { isControlPod } from "./control-pod.js";
import {
  applyTaskCreate,
  applyTaskUpdate,
  ClaudePlanEntry,
  createPostToolUseHook,
  createTaskHook,
  parseTaskCreateOutput,
  planEntries,
  registerHookCallback,
  TaskState,
  taskStateToPlanEntries,
  toolInfoFromToolUse,
  toolUpdateFromDiffToolResponse,
  toolUpdateFromToolResult,
} from "./tools.js";
import { nodeToWebReadable, nodeToWebWritable, Pushable, unreachable } from "./utils.js";

export const CLAUDE_CONFIG_DIR =
  process.env.CLAUDE_CONFIG_DIR ?? path.join(os.homedir(), ".claude");

const MAX_TITLE_LENGTH = 256;

function sanitizeTitle(text: string): string {
  // Replace newlines and collapse whitespace
  const sanitized = text
    .replace(/[\r\n]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (sanitized.length <= MAX_TITLE_LENGTH) {
    return sanitized;
  }
  return sanitized.slice(0, MAX_TITLE_LENGTH - 1) + "…";
}

/**
 * Logger interface for customizing logging output
 */
export interface Logger {
  log: (...args: any[]) => void;
  error: (...args: any[]) => void;
}

type AccumulatedUsage = {
  inputTokens: number;
  outputTokens: number;
  cachedReadTokens: number;
  cachedWriteTokens: number;
};

type UsageSnapshot = {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens: number;
  cache_creation_input_tokens: number;
};

const ZERO_USAGE = Object.freeze({
  input_tokens: 0,
  output_tokens: 0,
  cache_read_input_tokens: 0,
  cache_creation_input_tokens: 0,
});

const DEFAULT_CONTEXT_WINDOW = 200000;

/**
 * The auto-compact window every engine this adapter starts is given, in tokens, as
 * `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (brick 063fa47d). The value sits above every model's window
 * on purpose: the engine clamps it to each model's OWN window, so each model compacts at its full
 * window and a future model larger than 1M is not capped below its maximum. Measured on CC 2.1.334
 * with 100,000,000: claude-opus-5-5 → 1,000,000 / 967,000, haiku-4-5 → 200,000 / 167,000,
 * `autocompactSource: "env"`, beating the server flag's 400,000 (MEASUREMENT.md, addendum 3).
 * A lower compaction point chosen later is this one line.
 */
export const ENFORCED_AUTO_COMPACT_WINDOW = 100_000_000;

/**
 * The `usage_update._meta` key carrying where the engine auto-compacts, in tokens
 * (brick 4f3fa88c). The same key is emitted by codex-acp and pi-acp, so acpx reads one
 * shape for every harness. Absent when the point is unknown or auto-compaction is off.
 */
export const CONTEXT_COMPACTION_META_KEY = "contextCompaction";

/**
 * What the engine's own report says about the window, read at runtime through
 * `getContextUsage({detail:'summary'})` (brick 4f3fa88c, MEASUREMENT-ENGINE.md: the true
 * window is known before the first turn — 1,000,000 → compaction at 967,000;
 * 200,000 → 167,000). `compactAt` is `null` when the engine compacts nowhere we can name.
 *
 * ⚠️ `autoCompactThreshold` first, the `buffer` row only as a fallback: on every 200 k
 * model measured the buffer row is ABSENT while the threshold is present.
 *
 * `window` can legitimately read 400,000 on a 1M model: once the engine applies a
 * server-lowered auto window, `maxTokens` is that window — the one it measures usage
 * against and compacts in (brick 063fa47d MEASUREMENT.md) — while `modelUsage.contextWindow`
 * still says 1,000,000.
 */
export function engineContextFromUsage(
  usage: Pick<
    SDKControlGetContextUsageResponse,
    "maxTokens" | "autoCompactThreshold" | "isAutoCompactEnabled" | "categories"
  >,
): { window: number; compactAt: number | null } | undefined {
  const window = usage.maxTokens;
  if (typeof window !== "number" || !Number.isFinite(window) || window <= 0) {
    return undefined;
  }
  if (usage.isAutoCompactEnabled !== true) {
    return { window, compactAt: null };
  }
  if (typeof usage.autoCompactThreshold === "number" && usage.autoCompactThreshold > 0) {
    return { window, compactAt: usage.autoCompactThreshold };
  }
  const buffer = usage.categories?.find((category) => category.kind === "buffer");
  return { window, compactAt: buffer && buffer.tokens > 0 ? window - buffer.tokens : null };
}

/**
 * The window this adapter REPORTS in `usage_update.size`: the engine-confirmed one, else
 * **0 = unknown** (Daniel, 7f61daf9 DECISION.md C). Never the 200 k default or a
 * model-name guess — a context alarm computed against a guess fires falsely (M8b: a
 * "90 %" read on a 1 M session that was nowhere near compaction).
 *
 * Confirmed by the engine's report at session start, or by a `result`'s `modelUsage`.
 */
export function reportedContextWindow(
  session: Pick<Session, "contextWindowSize" | "contextWindowConfirmed">,
): number {
  return session.contextWindowConfirmed === true ? session.contextWindowSize : 0;
}

/** `{ _meta }` when there is anything to carry, else nothing — so an update with no
 *  metadata keeps the exact shape it had before. */
function withMeta(meta: Record<string, unknown> | undefined): { _meta?: Record<string, unknown> } {
  return meta && Object.keys(meta).length > 0 ? { _meta: meta } : {};
}

/** The `_meta` fragment naming the compaction point, or nothing when it is unknown. */
function contextCompactionMeta(
  session: Pick<Session, "autoCompactAt">,
): Record<string, unknown> | undefined {
  return typeof session.autoCompactAt === "number"
    ? { [CONTEXT_COMPACTION_META_KEY]: { atTokens: session.autoCompactAt } }
    : undefined;
}

// Coalescing bounds for the thinking-token progress signal. The SDK emits a
// `thinking_tokens` system message per stream frame during the (often
// redacted) thinking phase; forwarding each one would flood the client. We
// emit at most one `_meta` update per THINKING_TOKENS_THROTTLE_MS, or sooner
// if the running estimate jumped by at least THINKING_TOKENS_MIN_DELTA tokens.
const THINKING_TOKENS_THROTTLE_MS = 400;
const THINKING_TOKENS_MIN_DELTA = 64;

/**
 * Reliability surfacing constants — SHARED CONTRACT with the acpx-ui server and
 * the acpx CLI (conception §0). Keep these values in lockstep across the three
 * repos; they are intentionally named so a single edit retunes them.
 *
 *   RESUME_HEARTBEAT_MS  cadence of init/resume "still resuming — N s" heartbeats.
 *   INIT_HARD_MS         hard ceiling on init/resume; past this we throw a
 *                        structured terminal error instead of hanging forever.
 *   WEDGE_DISPLAY_MS     turn no-activity surfacing threshold ("no activity for N s").
 *
 * These make the silent hang VISIBLE; they are NOT a cure. A natively-blocked
 * child makes the SDK's `query.next()` never yield, so the guaranteed un-wedge
 * is an EXTERNAL process force-restart (owned by acpx). See CONCEPTION §3, §4.3,
 * §4.6.
 */
export const RESUME_HEARTBEAT_MS = 5_000;
export const INIT_HARD_MS = 300_000;
export const WEDGE_DISPLAY_MS = 90_000;

/** brick 21b73df0 — the `_meta` key of a parked prompt's `cancelled` response when Claude Code confirmed it took the
 *  message back before running it: `{"stopReason":"cancelled","_meta":{"withdrawn":true}}`. acpx reads it. */
export const WITHDRAWN_META_KEY = "withdrawn";

/** brick 21b73df0 — how long a Stop waits for Claude Code's interrupt receipt before answering the parked prompts
 *  without it (each then answers a plain `cancelled`, and the reader's fallback stops any turn it starts). */
const WITHDRAW_RECEIPT_WAIT_MS = 2_000;

/** brick 21b73df0 — the `system/init` capability that says `interrupt({ cancelQueued: true })` is honoured.
 *  Pinned against a real Claude Code by src/tests/sdk-cancel-queued-contract.test.ts. */
const CANCEL_QUEUED_CAPABILITY = "interrupt_cancel_queued_v1";

/**
 * Hard cap on `session.pendingSdkMessages` (the mid-await SDK-message buffer
 * introduced to close the `activePromptResolve` routing hole — CONCEPTION §1.1
 * A1). The buffer only grows while the prompt loop is mid-`await` between parks,
 * so in practice it holds a handful of messages at most. A count this large means
 * the loop is wedged and the buffer is masking it — so overflow is a LOUD failure
 * (stage `backgroundLoopError`, terminate the turn via the existing error path),
 * never a silent drop (silent drop is the bug being fixed).
 */
export const MAX_PENDING_SDK_MESSAGES = 4096;

/**
 * Opt-in, best-effort Tier-1 self-abort (CONCEPTION §4.3 Tier 1). When the env
 * var `ACP_TURN_NOACTIVITY_ABORT_MS` is set to a positive integer, a turn with
 * no delivered message for that many ms tears itself down (abort + close) and
 * the prompt throws a terminal error. OFF by default: this only frees wedges the
 * SDK can preempt — a natively-blocked child still needs the external restart.
 */
function turnNoActivityAbortMs(): number | null {
  const raw = process.env.ACP_TURN_NOACTIVITY_ABORT_MS;
  if (!raw) return null;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/** Terminal reason for the last turn, forwarded to the client so the acpx-ui
 *  server can surface it as `activity.lastTurnEndReason`. Mirrors the stop
 *  reasons already captured by the prompt loop. */
type LastTurnEndReason = "end_turn" | "max_tokens" | "max_turns" | "error" | "cancelled";

/** ext-notification method carrying ephemeral adapter status (resume heartbeat /
 *  turn no-activity). A side channel — NOT a `session/update` — so it advances
 *  the client's stream (defeating staleness) without changing the stream-tail
 *  kind the server uses to tell `resuming` from `working`. */
export const SESSION_STATUS_NOTIFICATION = "_claude/sessionStatus";
/** Out-of-band signal (NOT a `session/update`) emitted when the SDK reports a
 *  `model_refusal_fallback`: the active model refused the turn and the SDK
 *  transparently fell back to another model, retracting the already-streamed
 *  refused partial. Carries the retraction record so a client that tracks
 *  message identity can evict the superseded messages; non-handling clients
 *  ignore it (no transcript impact). */
export const MODEL_REFUSAL_FALLBACK_NOTIFICATION = "_claude/modelRefusalFallback";
/** `_meta` key carrying the terminal turn reason on the `PromptResponse`, and on
 *  the `usage_update` of a `result` that completes the prompt by error. Never on
 *  a mid-prompt `usage_update`: a `result` ends one model loop, not the ACP
 *  prompt, and acpx's turn watchdog treated the marker as "the turn is over"
 *  (brick a147982f, CONCEPTION §4.2 A1). */
export const LAST_TURN_END_REASON_META_KEY = "_claude/lastTurnEndReason";
/** `PromptRequest._meta` key: an opaque per-attempt id minted by the client
 *  (acpx). Echoed on {@link PROMPT_LIFECYCLE_NOTIFICATION} and on the
 *  `PromptResponse._meta`, so the client can attribute both to the attempt it
 *  guards (brick a147982f, CONCEPTION §4.1). */
export const PROMPT_ID_META_KEY = "_claude/promptId";
/** ext-notification (NOT a `session/update`, so frame counters stay correct)
 *  carrying `{ sessionId, promptId, phase }`, sent only for prompts that carried
 *  a {@link PROMPT_ID_META_KEY}:
 *  - `phase: "sdk_idle"` — from the background reader the moment it sees SDK
 *    idle while that prompt owns the stream; reason-less.
 *  - `phase: "completing"`, `lastTurnEndReason` — from the prompt loop just
 *    before it returns the response from SDK idle, or rejects the prompt. */
export const PROMPT_LIFECYCLE_NOTIFICATION = "_claude/promptLifecycle";
/** ext-notification (NOT a `session/update`; acpx keeps it off the activity
 *  clock) carrying the session's live background-task set, sent whenever that
 *  set changes, including to empty (brick cec4c064; acpx-ui design d4c1eb3f
 *  §4.1). REPLACE semantics, the same as the SDK's `background_tasks_changed`;
 *  ambient tasks are dropped. Payload:
 *  `{ sessionId, at, tasks: [{ taskId, taskType, description, startedAt, toolName? }] }`
 *  — `at` is this adapter's wall clock at the change, `startedAt` its first
 *  sight of the task id (kept across later payloads), and `toolName` the tool
 *  that started it, once `task_started` named one. */
export const BACKGROUND_TASKS_NOTIFICATION = "_claude/backgroundTasks";

/** Phase 3 (brick cb4ff31b, CONCEPTION §13.3 Contract 1): `_claude/backgroundTasks` v2. Every field
 *  below is optional on the wire, the v1 fields and REPLACE semantics are unchanged, and each
 *  payload carries the current value of every field it includes. */
/** Sent on every payload: this adapter re-sends a non-empty set at least this often. */
export const BACKGROUND_TASKS_KEEPALIVE_MS = 300_000;
/** A refresh carrying changed output is sent at most once per this interval. */
export const BACKGROUND_TASKS_REFRESH_MIN_MS = 120_000;
/** In-process `getTaskOutput` poll (and refresh evaluation) period while the set is non-empty. */
export const TASK_OUTPUT_POLL_MS = 30_000;
/** Each `getTaskOutput` call is raced against this; a late answer counts as a failure. */
export const TASK_OUTPUT_TIMEOUT_MS = 5_000;
/** After this many consecutive failures a task is no longer polled and its output fields are omitted. */
export const TASK_OUTPUT_MAX_FAILURES = 3;
/** Whole-params cap, bytes of JSON (UTF-8). */
export const BACKGROUND_TASKS_PARAMS_MAX_BYTES = 6144;
/**
 * ⚠️ `lastLine` / `lastLineBytes` gate — ON since release bgw-cb4ff31b, which ships with the acpx-ui
 * release that carries the cold-read marker recovery (CONCEPTION §13.3 "Required acpx-ui companion
 * before `lastLine` reaches any box"; both pins move in the same refresh). Output lines make set
 * lines frequent enough to push the `acpx/turn` marker out of a cold read's 16 KB window; an acpx-ui
 * WITHOUT that recovery would read an OPEN turn as not-running. Do not pair this adapter with such
 * an acpx-ui: turn it back to `false` instead.
 * While OFF, refreshes are keepalive-only (5 min) — the HoD's stated fallback — and every other v2
 * field is still sent. Pinned by the "gate default is ON" row; the OFF behaviour stays covered
 * through the per-instance override (`agent.backgroundTaskLastLine = false`) in
 * src/tests/background-tasks-v2.test.ts.
 */
export const BACKGROUND_TASK_LAST_LINE_ENABLED = true;
const TASK_DESCRIPTION_MAX_UNITS = 200;
const TASK_DESCRIPTION_SQUEEZED_UNITS = 80;
const TASK_DESCRIPTION_MIN_UNITS = 32;
const TASK_LAST_LINE_MAX_UNITS = 160;
const TASK_LAST_LINE_MAX_TASKS = 3;
const BASH_TIMEOUT_MAX_MS = 7_200_000;
const MONITOR_TIMEOUT_MAX_MS = 1_800_000;

/** ext-notification for turns the SDK runs while no prompt is in flight (a background task's
 *  completion wake, a Monitor tick, a teammate message): `{ sessionId, at, state }`, sent on each
 *  change of the SDK's `session_state_changed` state — and never during a prompt, whose turns acpx
 *  frames itself (CONCEPTION §13.3 Contract 2, D9's exact end signal). */
export const SESSION_STATE_NOTIFICATION = "_claude/sessionState";

type BackgroundTaskPayload = {
  taskId: string;
  taskType: string;
  description: string;
  startedAt: string;
  toolName?: string;
  timeoutMs?: number;
  persistent?: true;
  parentTaskId?: string;
  outputBytes?: number;
  outputChangedAt?: string;
  lastLine?: string;
  lastLineBytes?: number;
};

/** What the poller knows of one task's output. */
type TaskOutputState = {
  outputBytes?: number;
  outputChangedAt?: string;
  lastLine?: string;
  lastLineBytes?: number;
  failures: number;
  /** Polling gave up on this task ({@link TASK_OUTPUT_MAX_FAILURES}); its output fields are omitted. */
  stopped: boolean;
};

/** Per-session state behind {@link BACKGROUND_TASKS_NOTIFICATION}. */
type BackgroundTaskTracker = {
  /** The live non-ambient set as last reported by the SDK, in its order. */
  live: Array<{ taskId: string; taskType: string; description: string; parentTaskId?: string }>;
  /** First sight of each live task id (ISO), so `startedAt` never moves. */
  startedAt: Map<string, string>;
  /** taskId → the originating tool's name, from `task_started.tool_use_id`. */
  toolNames: Map<string, string>;
  /** taskId → the originating `tool_use_id`, to read the launch input (Bash/Monitor timeouts). */
  toolUseIds?: Map<string, string>;
  /** taskId → Monitor's tool result `{ timeoutMs, persistent }`. */
  monitorResults?: Map<string, { timeoutMs?: number; persistent?: boolean }>;
  /** taskId → the poller's view of its output. */
  output?: Map<string, TaskOutputState>;
  /** The last DELIVERED payload's tasks without output fields; an event with the same membership is not sent. */
  lastSentKey?: string;
  /** The last delivered payload's tasks with output fields; a refresh is due when they differ. */
  lastSentFullKey?: string;
  /** Wall clock (ms) of the last delivered payload — keepalive and refresh spacing. */
  lastSentAt?: number;
  /** The 30 s poll / refresh timer, set only while the set is non-empty. */
  timer?: ReturnType<typeof setInterval>;
  ticking?: boolean;
  /** `getTaskOutput` exists on this session's query: detected once per query. */
  pollQuery?: unknown;
  canPoll?: boolean;
};

let loggedNoTaskOutput = false;

// The escape characters ARE the point of these three patterns.
// eslint-disable-next-line no-control-regex
const ANSI_CSI = /\u001b\[[0-?]*[ -/]*[@-~]/g;
// OSC: ESC ] … terminated by BEL or ST (ESC \).
// eslint-disable-next-line no-control-regex
const ANSI_OSC = /\u001b\][^\u0007\u001b]*(?:\u0007|\u001b\\)?/g;
// Every C0 control except tab, DEL, and the C1 range; ESC itself included (a stray one).
// eslint-disable-next-line no-control-regex
const CONTROL_CHARS = /[\u0000-\u0008\u000a-\u001f\u007f-\u009f]/g;

/** Cut `text` to at most `max` UTF-16 units, ending in `…` when cut; never splits a surrogate pair. */
export function truncateUnits(text: string, max: number): string {
  // ⚠️ Keep this guard: the SDK types say `description` is a string, but a malformed entry must
  // pass through as v1 passed it — a throw here ends the prompt's turn (prompt-lifecycle P2 and
  // the "malformed entry" row in background-tasks-v2.test.ts).
  if (typeof text !== "string" || text.length <= max) return text;
  let end = max - 1;
  const code = text.charCodeAt(end - 1);
  if (code >= 0xd800 && code <= 0xdbff) end -= 1;
  return text.slice(0, end) + "…";
}

/** The last non-empty line of a task's output tail, as `lastLine` / `lastLineBytes` (Contract 1):
 *  ANSI CSI/OSC removed, other control characters except tab → space, trimmed, ≤ 160 units.
 *  `lastLineBytes` is the UTF-8 length of the cleaned line before trimming and truncation. */
export function lastOutputLine(
  output: string,
): { lastLine: string; lastLineBytes: number } | undefined {
  const lines = output.split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i--) {
    const cleaned = lines[i]
      .replace(ANSI_OSC, "")
      .replace(ANSI_CSI, "")
      .replace(CONTROL_CHARS, " ");
    const trimmed = cleaned.trim();
    if (trimmed.length === 0) continue;
    return {
      lastLine: truncateUnits(trimmed, TASK_LAST_LINE_MAX_UNITS),
      lastLineBytes: Buffer.byteLength(cleaned, "utf8"),
    };
  }
  return undefined;
}

/** A validated `get_task_output` answer, or undefined for any other shape. */
function validTaskOutput(
  r: unknown,
): { output: string; total_bytes: number; truncated: boolean } | undefined {
  if (!r || typeof r !== "object") return undefined;
  const o = r as { output?: unknown; total_bytes?: unknown; truncated?: unknown };
  if (typeof o.output !== "string") return undefined;
  if (typeof o.total_bytes !== "number" || !Number.isInteger(o.total_bytes) || o.total_bytes < 0)
    return undefined;
  if (typeof o.truncated !== "boolean") return undefined;
  return { output: o.output, total_bytes: o.total_bytes, truncated: o.truncated };
}

/** A positive finite number clamped to 1..max, else undefined. A non-positive or non-numeric
 *  timeout is "unknown", never a 1 ms deadline (which would read as overdue at once). */
function clampTimeout(value: unknown, max: number): number | undefined {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return undefined;
  return Math.min(Math.max(Math.round(value), 1), max);
}

function trackerOf(session: Session): BackgroundTaskTracker {
  return (session.backgroundTasks ??= { live: [], startedAt: new Map(), toolNames: new Map() });
}

function withoutOutputFields(task: BackgroundTaskPayload): BackgroundTaskPayload {
  const rest = { ...task };
  delete rest.outputBytes;
  delete rest.outputChangedAt;
  delete rest.lastLine;
  delete rest.lastLineBytes;
  return rest;
}

let loggedOverCap = false;

/**
 * The whole-params cap (Contract 1 as amended by CONCEPTION §13.5 item 1, HoD 2026-12-08): over
 * {@link BACKGROUND_TASKS_PARAMS_MAX_BYTES} of JSON, drop `lastLine`/`lastLineBytes` oldest-started
 * first, then cut descriptions to 80 units, then to 32 — in that order, each step only while still
 * over. Still over ⇒ sent anyway, one log line per process. A payload may hold more than 20 tasks;
 * acpx-ui keeps the first 20 on parse.
 * ⚠️ Do NOT add a step that drops tasks to make it fit (§13.3's "keep the first 20" was withdrawn):
 * atrium derives the state, the count, the deadlines and overdue from the set's membership, so a
 * missing task is a wrong state while an oversize line is only an oversize line. Pinned by the
 * worst-case and 40-task rows in src/tests/background-tasks-v2.test.ts.
 */
export function capBackgroundTasksParams(
  params: { tasks: BackgroundTaskPayload[] },
  logger?: Logger,
): void {
  const fits = () =>
    Buffer.byteLength(JSON.stringify(params), "utf8") <= BACKGROUND_TASKS_PARAMS_MAX_BYTES;
  if (fits()) return;
  const withLine = params.tasks
    .filter((t) => t.lastLine !== undefined)
    .sort((a, b) => a.startedAt.localeCompare(b.startedAt));
  for (const t of withLine) {
    delete t.lastLine;
    delete t.lastLineBytes;
    if (fits()) return;
  }
  for (const t of params.tasks) {
    t.description = truncateUnits(t.description, TASK_DESCRIPTION_SQUEEZED_UNITS);
  }
  if (fits()) return;
  for (const t of params.tasks) {
    t.description = truncateUnits(t.description, TASK_DESCRIPTION_MIN_UNITS);
  }
  if (fits() || loggedOverCap) return;
  loggedOverCap = true;
  logger?.log(
    `[claude-agent-acp] _claude/backgroundTasks params exceed ${BACKGROUND_TASKS_PARAMS_MAX_BYTES} bytes after every cap step; sent anyway (every task kept)`,
  );
}

/** Clear the poll / keepalive timer and the poller's state (set emptied, session closed, process died). */
function stopBackgroundTimer(tracker: BackgroundTaskTracker | undefined): void {
  if (!tracker) return;
  if (tracker.timer !== undefined) clearInterval(tracker.timer);
  tracker.timer = undefined;
  tracker.output?.clear();
}

/** ACP `session/set_config_option` id for the Claude Code output style.
 *  Deliberately IDENTICAL to the SDK `Settings` key `outputStyle`, so no
 *  mapping table exists anywhere to drift. acpx's `normalizeModeId` trims but
 *  never lowercases, so the camelCase survives the round trip.
 *  Design: https://acpx.devbox.nativai.de/?brick=4d16ab8b §3.1 */
export const OUTPUT_STYLE_CONFIG_ID = "outputStyle";
/** The harness's own id for "no style" — an ordinary advertised member of
 *  `available_output_styles`, not a sentinel.
 *
 *  ⚠️ THIS IS HOW A STYLE IS CLEARED. `applyFlagSettings({outputStyle: null})`
 *  — the documented general clear idiom, and what the sibling effort code uses
 *  — CANNOT clear a style set at creation: create-time settings and live
 *  `applyFlagSettings` occupy different slots in the flag tier (measured, brick
 *  4b2844f6 runs D/E, reproduced at the config layer in PROBES P8/P9). Every
 *  style we set arrives through the create-time/resume path, so `null` could
 *  never reach it. Reverting to default = persist this literal id and let the
 *  next resume compose it. */
export const DEFAULT_OUTPUT_STYLE_ID = "default";

type Session = {
  query: Query;
  input: Pushable<SDKUserMessage>;
  cancelled: boolean;
  cwd: string;
  /** Serialized snapshot of session-defining params (cwd, mcpServers) used to
   *  detect when loadSession/resumeSession is called with changed values. */
  sessionFingerprint: string;
  settingsManager: SettingsManager;
  accumulatedUsage: AccumulatedUsage;
  modes: SessionModeState;
  models: SessionModelState;
  modelInfos: ModelInfo[];
  configOptions: SessionConfigOption[];
  /** Output styles the harness advertised at init (`available_output_styles`).
   *  Kept so a rebuild of `configOptions` — which a model switch performs — can
   *  re-emit the `outputStyle` option instead of silently dropping it. Empty
   *  when the harness advertises none, in which case we advertise no option at
   *  all (honest "unsupported" rather than an empty dropdown). */
  availableOutputStyles: string[];
  promptRunning: boolean;
  /** The client's `_claude/promptId` of the prompt whose loop is consuming the
   *  stream; unset when that prompt carried none, or when no loop consumes it
   *  (idle-time turns). Gates the reader's `sdk_idle` lifecycle signal. */
  activePromptId?: string;
  pendingMessages: Map<string, { resolve: (cancelled: boolean) => void; order: number }>;
  nextPendingOrder: number;
  /** brick 21b73df0 — parked prompts a `cancel()` answered `cancelled` WITHOUT Claude Code confirming it took their
   *  message back (an older CLI, or a message it had already dequeued). Claude Code may still run such a message as
   *  a turn of its own; the reader recognises that turn by its user replay and stops it
   *  (`discardWithdrawnTurnMessage`). Optional: sessions built without it (tests) get it on first cancel. */
  withdrawnPromptUuids?: Set<string>;
  /** brick 21b73df0 — parked prompts whose message Claude Code confirmed it removed before running it (the
   *  interrupt receipt's `cancelled` list). Their response carries `_meta.withdrawn: true`. */
  confirmedWithdrawnUuids?: Set<string>;
  /** brick 21b73df0 — the `capabilities` Claude Code advertised on its `system/init`, read by the background reader.
   *  Undefined until the first init. */
  cliCapabilities?: string[];
  /** brick 21b73df0 — true from a withdrawn prompt's replay until its turn's idle: the turn is being interrupted and
   *  nothing of it reaches the client; `canUseTool` denies every tool it asks for. */
  discardingWithdrawnTurn?: boolean;
  abortController: AbortController;
  emitRawSDKMessages: boolean | SDKMessageFilter[];
  /** Resolve callback for the active prompt's current nextMessage() call. null when idle. */
  activePromptResolve: ((msg: SDKMessage | null) => void) | null;
  /** SDK messages that arrived while a prompt owns the stream (`promptRunning`)
   *  but its loop was mid-`await` (no resolver parked). The background reader
   *  buffers them here instead of diverting them to `handleIdleMessage`, which
   *  silently discarded turn-control messages (`session_state_changed`, user
   *  replays) and withheld the turn's response (RCA §1.2, CONCEPTION §1.1 A1).
   *  `nextMessage()` drains this FIFO before parking. A `null` entry is a
   *  stream-end / error sentinel so the loop still observes termination. */
  pendingSdkMessages: (SDKMessage | null)[];
  /** Error captured by the background reader loop, to be re-thrown by the prompt. */
  backgroundLoopError: Error | null;
  /** Context window size of the last top-level assistant model, carried across
   *  prompts so mid-stream usage_update notifications report a correct `size`
   *  before the turn's first result message arrives. Seeded (in precedence
   *  order) from a restored `contextWindowSizeHint` on resume (fix A), the
   *  positive heuristic (`inferContextWindowFromModel`), else
   *  DEFAULT_CONTEXT_WINDOW; refreshed from each result's modelUsage, and
   *  invalidated when the user switches the session's model. */
  contextWindowSize: number;
  /** Fix A (brick 92a994a0): an authoritative context window restored from a
   *  prior run (via `contextWindowSizeHint`), tagged with the model it belongs
   *  to. A resume can advertise one model (e.g. the box `default`) and then
   *  replay the session's pinned model; when that switch lands on `modelId`,
   *  the model-switch branch re-applies `size` here instead of resetting to the
   *  plain-alias heuristic (which would clobber a restored 1M back to 200k).
   *  Absent/`null` when nothing was restored. */
  restoredContextWindow?: { size: number; modelId: string } | null;
  /** `contextWindowSize` was confirmed by the ENGINE (its `getContextUsage` report or a
   *  `result`'s `modelUsage`), not seeded from a hint or a guess. Only a confirmed window is
   *  reported; otherwise `size` is 0 — see {@link reportedContextWindow}. Cleared on a
   *  model switch. */
  contextWindowConfirmed?: boolean;
  /** Where the engine auto-compacts, in tokens, from its own report; `null` = it does not
   *  (auto-compaction off); absent = not read yet. Cleared on a model switch. */
  autoCompactAt?: number | null;
  /** The window and point were last set by the ENGINE's own report (brick 063fa47d). From
   *  then on the engine is the only authority: a `result`'s `modelUsage.contextWindow` no
   *  longer overwrites the window, and a failed re-read reports UNKNOWN instead of keeping
   *  the engine's last value. See {@link ClaudeAcpAgent.refreshEngineContext}. */
  contextFromEngine?: boolean;
  /** Serialized engine re-reads; `queued` coalesces calls made while one waits to start. */
  engineRefresh?: { tail: Promise<void>; queued: boolean; usedIfUnknown: number };
  /** Accumulated task list for the session, keyed by task ID. Task IDs are
   *  per-session, so this state must not be shared across sessions. */
  taskState: TaskState;
  /** Created on first use by {@link ClaudeAcpAgent.onBackgroundTasksChanged}. */
  backgroundTasks?: BackgroundTaskTracker;
  /** The SDK's newest `session_state_changed` state, tracked for EVERY such message the reader sees
   *  (prompt turns and discarded turns included), so an idle-time turn's {@link SESSION_STATE_NOTIFICATION}
   *  is sent exactly on a change. */
  sdkState?: string;
};

/** Compute a stable fingerprint of the session-defining params so we can
 *  detect when a loadSession/resumeSession call requires tearing down and
 *  recreating the underlying Query process.  MCP servers are sorted by name
 *  so that ordering differences don't trigger unnecessary recreations. */
function computeSessionFingerprint(params: {
  cwd: string;
  mcpServers?: NewSessionRequest["mcpServers"];
}): string {
  const servers = [...(params.mcpServers ?? [])].sort((a, b) => a.name.localeCompare(b.name));
  return JSON.stringify({ cwd: params.cwd, mcpServers: servers });
}

type BackgroundTerminal =
  | {
      handle: TerminalHandle;
      status: "started";
      lastOutput: TerminalOutputResponse | null;
    }
  | {
      status: "aborted" | "exited" | "killed" | "timedOut";
      pendingOutput: TerminalOutputResponse;
    };

export type SDKMessageFilter = {
  type: string;
  subtype?: string;
  origin?: SDKMessageOrigin["kind"];
};

/**
 * Extra metadata that can be given when creating a new session.
 */
export type NewSessionMeta = {
  claudeCode?: {
    /**
     * Options forwarded to Claude Code when starting a new session.
     * Those parameters will be ignored and managed by ACP:
     *   - cwd
     *   - includePartialMessages
     *   - allowDangerouslySkipPermissions
     *   - permissionMode
     *   - canUseTool
     *   - executable
     * Those parameters will be used and updated to work with ACP:
     *   - hooks (merged with ACP's hooks)
     *   - mcpServers (merged with ACP's mcpServers)
     *   - allowedTools (merged with ACP's Grep/Glob opt-in)
     *   - disallowedTools (merged with ACP's disallowedTools)
     *   - tools (passed through; defaults to claude_code preset if not provided)
     */
    options?: Options;
    /**
     * When set, raw SDK messages are emitted as extNotification("_claude/sdkMessage", message)
     * in addition to normal processing.
     * - true: emit all messages
     * - false/undefined: emit nothing (default)
     * - SDKMessageFilter[]: emit only messages matching at least one filter
     */
    emitRawSDKMessages?: boolean | SDKMessageFilter[];
    /**
     * Authoritative context-window size (in tokens) that a previous run of
     * this session already learned from the SDK's `result.modelUsage`, passed
     * back in on resume so the restored session reports the correct window
     * from its first mid-stream `usage_update` instead of re-guessing from the
     * heuristic. The window is a stable property of (model, account); the
     * caller (acpx) remembers the last authoritative value per session-model
     * and invalidates it on a model change. Takes precedence over the
     * heuristic when a positive value is supplied. See `createSession`.
     */
    contextWindowSizeHint?: number;
    /**
     * The model id `contextWindowSizeHint` was learned for. Because a resume
     * can advertise a different model first (e.g. the box `default`) and then
     * replay the session's pinned model, the restored window must be tagged
     * with its model so the model-switch reset re-applies it (instead of the
     * heuristic) when the session settles on that model. Without this, the
     * replay clobbers the restored 1M back to the plain-alias heuristic (200k).
     */
    contextWindowSizeHintModel?: string;
    /**
     * Claude Code output style for this session — the harness setting that
     * rewrites the assistant's system prompt to set role, tone and default
     * format. An OPAQUE, non-empty string: the identifier is a style's `name:`
     * frontmatter and MAY contain spaces (measured: "Nativai Probe Shared").
     * Never a slug, enum, or filename, and never case-folded — the built-ins are
     * `default` (lowercase) plus `Proactive`/`Explanatory`/`Learning`
     * (capitalised), so folding either way breaks one end.
     *
     * Its own `_meta` field ON PURPOSE, NOT `options.settings`: the adapter
     * drops its entire `creationSettings` object when the caller supplies
     * `settings` (see the `!userProvidedOptions?.settings` guard in
     * `createSession`), so routing the style through the caller-options
     * passthrough would silently disable the reasoning-effort pin — a
     * regression in an unrelated feature with no error anywhere.
     *
     * The adapter folds this into the flag-tier creation `settings` object, at
     * session creation AND on resume/load, so the style is in force from turn 1.
     * There is deliberately no mid-session apply — see `applyConfigOptionValue`.
     * Design: https://acpx.devbox.nativai.de/?brick=4d16ab8b §2.3(e), §3.1.
     */
    outputStyle?: string;
  };
  additionalRoots?: string[];
};

/**
 * Extra metadata for 'gateway' authentication requests.
 */
type GatewayAuthMeta = {
  /**
   * These parameters are mapped to environment variables to:
   * - Redirect API calls via baseUrl
   * - Inject custom headers
   * - Bypass the default Claude login requirement
   */
  gateway: {
    baseUrl: string;
    headers: Record<string, string>;
  };
};

type GatewayAuthRequest = AuthenticateRequest & { _meta?: GatewayAuthMeta };

/**
 * Subagent info cached when a teammate is spawned (keyed by parent tool use ID).
 */
type SubagentInfo = {
  agentId: string;
  name: string;
  color?: string;
};

/**
 * Extra metadata that the agent provides for each tool_call / tool_update update.
 */
export type ToolUpdateMeta = {
  claudeCode?: {
    /* The name of the tool that was used in Claude Code. */
    toolName: string;
    /* The structured output provided by Claude Code. */
    toolResponse?: unknown;
    /* Status tag, e.g. 'teammate_spawned' when a subagent is launched. */
    status?: string;
    /* The parent tool use ID when this message originated from a subagent. */
    parentToolUseId?: string;
    /* Subagent identifier, e.g. 'poet-a@haiku-demo'. */
    subagentId?: string;
    /* Subagent display name, e.g. 'poet-a'. */
    subagentName?: string;
    /* Subagent color, e.g. 'blue'. */
    subagentColor?: string;
    /* Last tool name used by the subagent, from task_progress. */
    taskLastToolName?: string;
  };
  /* Terminal metadata for Bash tool execution, matching codex-acp's _meta protocol. */
  terminal_info?: {
    terminal_id: string;
  };
  terminal_output?: {
    terminal_id: string;
    data: string;
  };
  terminal_exit?: {
    terminal_id: string;
    exit_code: number;
    signal: string | null;
  };
};

export type ToolUseCache = {
  [key: string]: {
    type: "tool_use" | "server_tool_use" | "mcp_tool_use";
    id: string;
    name: string;
    input: unknown;
  };
};

export async function claudeCliPath(): Promise<string> {
  if (process.env.CLAUDE_CODE_EXECUTABLE) {
    return process.env.CLAUDE_CODE_EXECUTABLE;
  }
  // The SDK's CLI is a native binary shipped as a platform-specific optional
  // dependency of @anthropic-ai/claude-agent-sdk. Resolve via a require bound
  // to the SDK so nested installs are found even when npm doesn't hoist.
  const { createRequire } = await import("node:module");
  const req = createRequire(import.meta.resolve("@anthropic-ai/claude-agent-sdk"));
  const ext = process.platform === "win32" ? ".exe" : "";
  // On linux, both glibc and musl variants may be installed side-by-side
  // (e.g. bunx hydrates every optional dep), so picking one by trial is
  // unreliable: the wrong binary segfaults at runtime instead of failing to
  // spawn. Detect the runtime libc and prefer the matching variant, falling
  // back to the other only if the preferred one isn't installed.
  const candidates =
    process.platform === "linux"
      ? isMuslLibc()
        ? [
            `@anthropic-ai/claude-agent-sdk-linux-${process.arch}-musl/claude${ext}`,
            `@anthropic-ai/claude-agent-sdk-linux-${process.arch}/claude${ext}`,
          ]
        : [
            `@anthropic-ai/claude-agent-sdk-linux-${process.arch}/claude${ext}`,
            `@anthropic-ai/claude-agent-sdk-linux-${process.arch}-musl/claude${ext}`,
          ]
      : [`@anthropic-ai/claude-agent-sdk-${process.platform}-${process.arch}/claude${ext}`];
  for (const candidate of candidates) {
    try {
      return req.resolve(candidate);
    } catch {
      // try next candidate
    }
  }
  throw new Error(
    `Claude native binary not found for ${process.platform}-${process.arch}. ` +
      `Reinstall @anthropic-ai/claude-agent-sdk without --omit=optional, or set CLAUDE_CODE_EXECUTABLE.`,
  );
}

function isMuslLibc(): boolean {
  // process.report.getReport().header.glibcVersionRuntime is populated when
  // Node is dynamically linked against glibc, and absent on musl.
  const report = process.report?.getReport() as
    | { header?: { glibcVersionRuntime?: string } }
    | undefined;
  return !report?.header?.glibcVersionRuntime;
}

function shouldHideClaudeAuth(): boolean {
  return process.argv.includes("--hide-claude-auth");
}

// Bypass Permissions doesn't work if we are a root/sudo user
const IS_ROOT = (process.geteuid?.() ?? process.getuid?.()) === 0;
const ALLOW_BYPASS = !IS_ROOT || !!process.env.IS_SANDBOX;

// Slash commands that the SDK handles locally without replaying the user
// message and without invoking the model.
const LOCAL_ONLY_COMMANDS = new Set(["/context", "/heapdump", "/extra-usage"]);

// The Claude SDK persists local slash command invocations (e.g. `/model`) and
// their output as user messages in the session transcript, wrapping the
// payload in these XML-like markers that the CLI uses for its own display.
// The live prompt loop drops them; replay must strip them too or they leak
// into the UI on session/load.
const LOCAL_COMMAND_TAG_PATTERN =
  /<(command-name|command-message|command-args|local-command-stdout|local-command-stderr)>[\s\S]*?<\/\1>/g;

function stripMarkerTags(text: string): string {
  return text.replace(LOCAL_COMMAND_TAG_PATTERN, "");
}

/**
 * Return user-message content with local-command marker tags removed, or
 * `null` if nothing meaningful remains (caller should skip the message).
 * Preserves real prose that's mixed in alongside the markers — e.g. a
 * message like `<command-name>…</command-name>hi` becomes `hi`.
 */
export function stripLocalCommandMetadata(content: unknown): unknown | null {
  if (typeof content === "string") {
    const stripped = stripMarkerTags(content);
    return stripped.trim() === "" ? null : stripped;
  }
  if (!Array.isArray(content)) return content;

  const kept: unknown[] = [];
  for (const block of content) {
    if (
      block &&
      typeof block === "object" &&
      "type" in block &&
      (block as { type: unknown }).type === "text" &&
      "text" in block &&
      typeof (block as { text: unknown }).text === "string"
    ) {
      const stripped = stripMarkerTags((block as { text: string }).text);
      if (stripped.trim() === "") continue;
      kept.push({ ...(block as object), text: stripped });
    } else {
      kept.push(block);
    }
  }
  if (kept.length === 0) return null;
  return kept;
}

export function isLocalCommandMetadata(content: unknown): boolean {
  return stripLocalCommandMetadata(content) === null;
}

const PERMISSION_MODE_ALIASES: Record<string, PermissionMode> = {
  auto: "auto",
  default: "default",
  acceptedits: "acceptEdits",
  dontask: "dontAsk",
  plan: "plan",
  bypasspermissions: "bypassPermissions",
  bypass: "bypassPermissions",
};

export function resolvePermissionMode(
  defaultMode?: unknown,
  logger: Logger = console,
): PermissionMode {
  if (defaultMode === undefined) {
    return "default";
  }

  if (typeof defaultMode !== "string") {
    logger.error("Ignoring permissions.defaultMode from settings: expected a string.");
    return "default";
  }

  const normalized = defaultMode.trim().toLowerCase();
  if (normalized === "") {
    logger.error("Ignoring permissions.defaultMode from settings: expected a non-empty string.");
    return "default";
  }

  const mapped = PERMISSION_MODE_ALIASES[normalized];
  if (!mapped) {
    logger.error(`Ignoring permissions.defaultMode from settings: unknown value '${defaultMode}'.`);
    return "default";
  }

  if (mapped === "bypassPermissions" && !ALLOW_BYPASS) {
    logger.error(
      "Ignoring permissions.defaultMode from settings: bypassPermissions is not available when running as root.",
    );
    return "default";
  }

  return mapped;
}

/**
 * Builds the label for the "Always Allow" permission option so the user can see
 * the exact scope they are committing to. Uses the SDK-provided suggestions
 * when available (e.g. `Bash(npm test:*)`) and falls back to naming the whole
 * tool so "Always Allow" is never a blank check without disclosure.
 */
export function describeAlwaysAllow(
  suggestions: PermissionUpdate[] | undefined,
  toolName: string,
): string {
  if (!suggestions || suggestions.length === 0) {
    return `Always Allow all ${toolName}`;
  }

  const ruleLabels: string[] = [];
  const directories: string[] = [];

  for (const update of suggestions) {
    if (update.type === "addRules" && update.behavior === "allow") {
      for (const rule of update.rules) {
        ruleLabels.push(
          rule.ruleContent ? `${rule.toolName}(${rule.ruleContent})` : `all ${rule.toolName}`,
        );
      }
    } else if (update.type === "addDirectories") {
      directories.push(...update.directories);
    }
  }

  const parts: string[] = [];
  if (ruleLabels.length > 0) {
    parts.push(ruleLabels.join(", "));
  }
  if (directories.length > 0) {
    parts.push(`access to ${directories.join(", ")}`);
  }

  if (parts.length === 0) {
    return `Always Allow all ${toolName}`;
  }

  return `Always Allow ${parts.join(" and ")}`;
}

// Implement the ACP Agent interface
export class ClaudeAcpAgent implements Agent {
  sessions: {
    [key: string]: Session;
  };
  client: AgentSideConnection;
  toolUseCache: ToolUseCache;
  backgroundTerminals: { [key: string]: BackgroundTerminal } = {};
  clientCapabilities?: ClientCapabilities;
  logger: Logger;
  gatewayAuthRequest?: GatewayAuthRequest;
  /** Maps parent tool use ID → subagent info for spawned teammates. */
  subagentCache: Map<string, SubagentInfo> = new Map();
  /** Per-instance copy of {@link BACKGROUND_TASK_LAST_LINE_ENABLED}; only tests set it. */
  backgroundTaskLastLine = BACKGROUND_TASK_LAST_LINE_ENABLED;
  /** Bound on one engine re-read ({@link refreshEngineContext}). A turn's end awaits the
   *  pending re-read, so this caps how long a hung control request can hold it. Measured:
   *  a summary read answers in ~80 ms (brick 063fa47d). */
  engineRereadTimeoutMs = 5_000;

  /**
   * Creation params of the most recent `session/fork` on this connection.
   *
   * When acpx copies a Claude session it does NOT trust the id our
   * `unstable_forkSession` returns: it materializes its own *durable* forked
   * transcript (a fresh, independent session id) and then drives
   * `session/set_model` / `session/set_config_option` on that id over the same
   * connection — without a preceding `session/resume`. That id was therefore
   * never registered in `sessions`, so the config op would fail "Session not
   * found". We keep the fork's creation context here so those ops can lazily
   * resume the durable transcript from disk (see `resolveSessionForConfigOp`).
   */
  private lastForkContext?: {
    cwd: string;
    mcpServers: NewSessionRequest["mcpServers"];
    additionalDirectories?: NewSessionRequest["additionalDirectories"];
    _meta?: NewSessionRequest["_meta"];
  };

  constructor(client: AgentSideConnection, logger?: Logger) {
    this.sessions = {};
    this.client = client;
    this.toolUseCache = {};
    this.logger = logger ?? console;
  }

  async initialize(request: InitializeRequest): Promise<InitializeResponse> {
    this.clientCapabilities = request.clientCapabilities;

    // Bypasses standard auth by routing requests through a custom Anthropic-protocol gateway.
    // Only offered when the client advertises `auth._meta.gateway` capability.
    const supportsGatewayAuth = request.clientCapabilities?.auth?._meta?.gateway === true;

    const gatewayAuthMethod: AuthMethod = {
      id: "gateway",
      name: "Custom model gateway",
      description: "Use a custom gateway to authenticate and access models",
      _meta: {
        gateway: {
          protocol: "anthropic",
        },
      },
    };

    const gatewayBedrockAuthMethod: AuthMethod = {
      id: "gateway-bedrock",
      name: "Custom model gateway",
      description: "Use a custom gateway to authenticate and access models",
      _meta: {
        gateway: {
          protocol: "bedrock",
        },
      },
    };

    const supportsTerminalAuth = request.clientCapabilities?.auth?.terminal === true;
    const supportsMetaTerminalAuth = request.clientCapabilities?._meta?.["terminal-auth"] === true;

    // Detect remote environments where the OAuth browser redirect to localhost
    // won't work. This matches the SDK's internal isRemote check. In these cases,
    // the `auth login` subcommand would fall back to a device-code-like manual
    // flow, which doesn't work well over ACP, so we offer the TUI login instead.
    const isRemote = !!(
      process.env.NO_BROWSER ||
      process.env.SSH_CONNECTION ||
      process.env.SSH_CLIENT ||
      process.env.SSH_TTY ||
      process.env.CLAUDE_CODE_REMOTE
    );
    const terminalAuthMethods: AuthMethod[] = [];

    if (isRemote) {
      const remoteLoginMethod: AuthMethod = {
        description: "Run `claude /login` in the terminal",
        name: "Log in with Claude",
        id: "claude-login",
        type: "terminal",
        args: ["--cli"],
      };

      if (supportsMetaTerminalAuth) {
        remoteLoginMethod._meta = {
          "terminal-auth": {
            command: process.execPath,
            args: [...process.argv.slice(1), "--cli"],
            label: "Claude Login",
          },
        };
      }

      if (!shouldHideClaudeAuth() && (supportsTerminalAuth || supportsMetaTerminalAuth)) {
        terminalAuthMethods.push(remoteLoginMethod);
      }
    } else {
      const claudeLoginMethod: AuthMethod = {
        description: "Use Claude subscription ",
        name: "Claude Subscription",
        id: "claude-ai-login",
        type: "terminal",
        args: ["--cli", "auth", "login", "--claudeai"],
      };

      const consoleLoginMethod: AuthMethod = {
        description: "Use Anthropic Console (API usage billing)",
        name: "Anthropic Console",
        id: "console-login",
        type: "terminal",
        args: ["--cli", "auth", "login", "--console"],
      };

      if (supportsMetaTerminalAuth) {
        const baseArgs = process.argv.slice(1);
        claudeLoginMethod._meta = {
          "terminal-auth": {
            command: process.execPath,
            args: [...baseArgs, "--cli", "auth", "login", "--claudeai"],
            label: "Claude Login",
          },
        };
        consoleLoginMethod._meta = {
          "terminal-auth": {
            command: process.execPath,
            args: [...baseArgs, "--cli", "auth", "login", "--console"],
            label: "Anthropic Console Login",
          },
        };
      }

      if (!shouldHideClaudeAuth() && (supportsTerminalAuth || supportsMetaTerminalAuth)) {
        terminalAuthMethods.push(claudeLoginMethod);
      }
      if (supportsTerminalAuth || supportsMetaTerminalAuth) {
        terminalAuthMethods.push(consoleLoginMethod);
      }
    }

    return {
      protocolVersion: 1,
      agentCapabilities: {
        _meta: {
          claudeCode: {
            promptQueueing: true,
          },
        },
        promptCapabilities: {
          image: true,
          embeddedContext: true,
        },
        mcpCapabilities: {
          http: true,
          sse: true,
        },
        loadSession: true,
        sessionCapabilities: {
          additionalDirectories: {},
          close: {},
          delete: {},
          fork: {},
          list: {},
          resume: {},
        },
      },
      agentInfo: {
        name: packageJson.name,
        title: "Claude Agent",
        version: packageJson.version,
      },
      authMethods: [
        ...terminalAuthMethods,
        ...(supportsGatewayAuth ? [gatewayAuthMethod, gatewayBedrockAuthMethod] : []),
      ],
    };
  }

  async newSession(params: NewSessionRequest): Promise<NewSessionResponse> {
    const response = await this.createSession(params, {
      // Revisit these meta values once we support resume
      resume: (params._meta as NewSessionMeta | undefined)?.claudeCode?.options?.resume,
    });
    // Needs to happen after we return the session
    setTimeout(() => {
      this.sendAvailableCommandsUpdate(response.sessionId);
      void this.sendEngineContextUpdate(response.sessionId);
      void this.announceBackgroundTasks(response.sessionId);
    }, 0);
    return response;
  }

  async unstable_forkSession(params: ForkSessionRequest): Promise<ForkSessionResponse> {
    // Remember the fork's creation context so a follow-up set_model/config on
    // acpx's out-of-band durable fork id can lazily resume it (see
    // `lastForkContext` / `resolveSessionForConfigOp`).
    this.lastForkContext = {
      cwd: params.cwd,
      mcpServers: params.mcpServers ?? [],
      additionalDirectories: params.additionalDirectories,
      _meta: params._meta,
    };
    const response = await this.createSession(
      {
        cwd: params.cwd,
        mcpServers: params.mcpServers ?? [],
        additionalDirectories: params.additionalDirectories,
        _meta: params._meta,
      },
      {
        resume: params.sessionId,
        forkSession: true,
      },
    );
    // Needs to happen after we return the session
    setTimeout(() => {
      this.sendAvailableCommandsUpdate(response.sessionId);
      void this.sendEngineContextUpdate(response.sessionId);
      void this.announceBackgroundTasks(response.sessionId);
    }, 0);
    return response;
  }

  /**
   * `session/resume`. Together with `loadSession` below this is the seam the
   * whole output-style LIVE control rests on (brick 4d16ab8b A6c): both funnel
   * into `getOrCreateSession` → `createSession`, which composes
   * `_meta.claudeCode.outputStyle` into the flag-tier creation settings. A
   * resume carrying a changed style rebuilds the system prompt with it while
   * preserving the conversation — measured, with a negative control, and
   * `session_id` unchanged. There is no separate resume-time style path to
   * maintain, and there must not become one.
   */
  async resumeSession(params: ResumeSessionRequest): Promise<ResumeSessionResponse> {
    const result = await this.getOrCreateSession(params);

    // Needs to happen after we return the session
    setTimeout(() => {
      this.sendAvailableCommandsUpdate(params.sessionId);
      void this.sendEngineContextUpdate(params.sessionId);
      void this.announceBackgroundTasks(params.sessionId);
    }, 0);
    return result;
  }

  async loadSession(params: LoadSessionRequest): Promise<LoadSessionResponse> {
    const result = await this.getOrCreateSession(params);

    await this.replaySessionHistory(params.sessionId);

    // Send available commands after replay so it doesn't interleave with history
    setTimeout(() => {
      this.sendAvailableCommandsUpdate(params.sessionId);
      void this.sendEngineContextUpdate(params.sessionId);
      void this.announceBackgroundTasks(params.sessionId);
    }, 0);

    return result;
  }

  async listSessions(params: ListSessionsRequest): Promise<ListSessionsResponse> {
    const sdk_sessions = await listSessions({ dir: params.cwd ?? undefined });
    const sessions = [];

    for (const session of sdk_sessions) {
      if (!session.cwd) continue;
      sessions.push({
        sessionId: session.sessionId,
        cwd: session.cwd,
        title: sanitizeTitle(session.summary),
        updatedAt: new Date(session.lastModified).toISOString(),
      });
    }
    return {
      sessions,
    };
  }

  async authenticate(_params: AuthenticateRequest): Promise<void> {
    if (_params.methodId === "gateway" || _params.methodId === "gateway-bedrock") {
      this.gatewayAuthRequest = _params as GatewayAuthRequest;
      return;
    }
    throw new Error("Method not implemented.");
  }

  async prompt(params: PromptRequest): Promise<PromptResponse> {
    const session = this.sessions[params.sessionId];
    if (!session) {
      throw new Error("Session not found");
    }

    session.cancelled = false;
    // A2 (RCA §1.3): the `accumulatedUsage` reset is NOT done here at entry.
    // A concurrent prompt() that resets on entry — then immediately parks behind
    // the running turn (below) — zeroes the RUNNING turn's eventual
    // `sessionUsage(session)` response. Instead each ownership branch below resets
    // only when this prompt actually takes the stream.

    let lastAssistantTotalUsage: number | null = null;
    let lastAssistantUsage: UsageSnapshot | null = null;
    let lastAssistantModel: string | null = null;
    // When the Claude SDK classifies a turn as failed (e.g. rate limit, auth
    // problem, billing), it sets a categorical `error` field on the
    // `SDKAssistantMessage` that precedes the final `result` message. We
    // capture it here so the subsequent `RequestError.internalError` can
    // forward it to clients as structured `data`, sparing them from
    // pattern-matching on the human-readable message text.
    let lastAssistantError: SDKAssistantMessageError | undefined;
    // Tracks whether we're inside a compaction. The SDK emits the terminal
    // `status` (compact_result success/failed) twice for a single failed
    // compaction, and the two messages are indistinguishable — so we report the
    // outcome only while a compaction is in progress, then clear this. A fresh
    // `compacting` status sets it again, so every distinct compaction (e.g.
    // repeated auto-compactions in a long turn) is still shown.
    let compactionInProgress = false;

    const userMessage = promptToClaude(params);

    const requestedPromptId = params._meta?.[PROMPT_ID_META_KEY];
    const promptId =
      typeof requestedPromptId === "string" && requestedPromptId.length > 0
        ? requestedPromptId
        : undefined;
    /** Best-effort: the write must never change the prompt's outcome. */
    const sendCompleting = async (reason: LastTurnEndReason): Promise<void> => {
      if (!promptId) return;
      try {
        await this.client.extNotification(PROMPT_LIFECYCLE_NOTIFICATION, {
          sessionId: params.sessionId,
          promptId,
          phase: "completing",
          lastTurnEndReason: reason,
        });
      } catch (err) {
        this.logger.error(
          `Session ${params.sessionId}: failed to send prompt lifecycle "completing":`,
          err,
        );
      }
    };

    const promptUuid = randomUUID();
    userMessage.uuid = promptUuid;

    // These local-only commands return a result without replaying the user
    // message. Mark promptReplayed=true so their result isn't consumed as a
    // background task result.
    const firstText = params.prompt[0]?.type === "text" ? params.prompt[0].text : "";
    const isLocalOnlyCommand =
      firstText.startsWith("/") && LOCAL_ONLY_COMMANDS.has(firstText.split(" ", 1)[0]);

    if (session.promptRunning) {
      session.input.push(userMessage);
      const order = session.nextPendingOrder++;
      const cancelled = await new Promise<boolean>((resolve) => {
        session.pendingMessages.set(promptUuid, { resolve, order });
      });
      if (cancelled) {
        // brick 21b73df0 — positive evidence only: Claude Code itself listed this message as cancelled before it ran.
        // Never inferred from an absence: an unconfirmed withdrawal answers a plain `cancelled`.
        if (session.confirmedWithdrawnUuids?.delete(promptUuid)) {
          return { stopReason: "cancelled", _meta: { [WITHDRAWN_META_KEY]: true } };
        }
        return { stopReason: "cancelled" };
      }
      // A2: reset now — the running turn has ended and this prompt is taking
      // over the stream (handoff). Resetting at entry would have zeroed that
      // turn's usage while we were still parked behind it.
      session.accumulatedUsage = {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      };
    } else {
      // Fresh turn taking the stream immediately: reset before pushing so no
      // concurrently-read result can be zeroed after it is counted.
      session.accumulatedUsage = {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      };
      session.input.push(userMessage);
    }

    session.promptRunning = true;
    session.activePromptId = promptId;
    let handedOff = false;
    let errored = false;
    let stopReason: StopReason = "end_turn";
    // Terminal reason for THIS turn, forwarded to the client (CONCEPTION §3, D3).
    // Set when a `result` message arrives; consumed by the final `usage_update`
    // and the `PromptResponse`.
    let lastTurnEndReason: LastTurnEndReason | undefined;

    // Per-turn throttle state for the thinking-token progress signal (consumed
    // by the `thinking_tokens` case below). Reset implicitly each prompt.
    let lastThinkingTokensAt = 0;
    let lastThinkingTokensValue = -1;

    /** Waits for the background reader loop to deliver the next SDK message.
     *  Drains any messages the reader buffered while this loop was mid-`await`
     *  (A1) before parking. FIFO is structurally guaranteed: the reader only
     *  buffers when no resolver is parked, and this loop never parks while the
     *  buffer is non-empty — single event loop, no interleaving window. */
    const nextMessage = (): Promise<SDKMessage | null> => {
      if (session.pendingSdkMessages.length > 0) {
        return Promise.resolve(session.pendingSdkMessages.shift() ?? null);
      }
      return new Promise((resolve) => {
        session.activePromptResolve = resolve;
      });
    };

    // Turn no-activity surfacing (CONCEPTION §3) + optional Tier-1 self-abort
    // (§4.3). Reset on every delivered message; if WEDGE_DISPLAY_MS elapses with
    // no message we emit "no activity for N s". This runs on the adapter's event
    // loop, which stays ALIVE during a wedge (only the SDK child / query.next()
    // is blocked), so the timer still fires. SURFACING ONLY — it does not abort
    // the wedge unless the opt-in self-abort env var is set; the guaranteed cure
    // is an external force-restart.
    //
    // ONE-SHOT per silent stretch (re-armed only when real activity resumes).
    // CRITICAL: acpx persists every adapter notification to the session stream
    // and bumps `event_log.last_write_at` on each write (raw tap — acpx
    // runtime.ts onAcpMessage / queue-owner-runtime.ts). The acpx-ui server's
    // wedge clock is `now - last_write_at`, so a RECURRING marker would reset
    // that clock every WEDGE_DISPLAY_MS and MASK the wedge forever (never
    // detected → watchdog never restarts). One-shot bounds any clock disturbance
    // to a single bump. (acpx guards `_claude/sessionStatus` from the
    // last_write_at bump as the complete cross-repo fix.)
    let lastActivityAt = Date.now();
    let noActivityNotified = false;
    const selfAbortMs = turnNoActivityAbortMs();
    const noActivityTimer = setInterval(() => {
      const elapsedMs = Date.now() - lastActivityAt;
      if (elapsedMs < WEDGE_DISPLAY_MS) return;
      const seconds = Math.round(elapsedMs / 1000);
      if (!noActivityNotified) {
        noActivityNotified = true;
        void this.client
          .extNotification(SESSION_STATUS_NOTIFICATION, {
            sessionId: params.sessionId,
            phase: "turn_no_activity",
            elapsedMs,
            message: `no activity for ${seconds}s`,
          })
          .catch(() => {});
      }
      if (selfAbortMs !== null && elapsedMs >= selfAbortMs) {
        // Best-effort Tier-1 self-abort (OFF unless ACP_TURN_NOACTIVITY_ABORT_MS
        // is set). Stage a terminal error, then teardown (abort + close). The
        // teardown's cancel() resolves the parked nextMessage() so the loop
        // re-throws this error. NOT guaranteed to free a natively-blocked child.
        this.logger.error(
          `Session ${params.sessionId}: no activity for ${seconds}s — best-effort ` +
            `self-abort (external restart is the guaranteed recovery).`,
        );
        session.backgroundLoopError ??= new Error(
          `Turn aborted: no activity for ${seconds}s. Best-effort self-abort; if the ` +
            `agent is natively blocked, an external process restart is required.`,
        );
        clearInterval(noActivityTimer);
        void this.teardownSession(params.sessionId);
      }
    }, WEDGE_DISPLAY_MS);

    try {
      while (true) {
        const message = await nextMessage();
        // Reset the no-activity timer: the background loop just delivered.
        // Re-arm the one-shot so a fresh silent stretch can surface again.
        lastActivityAt = Date.now();
        noActivityNotified = false;

        if (!message) {
          // Background loop signalled done or errored.
          if (session.backgroundLoopError) {
            throw session.backgroundLoopError;
          }
          if (session.cancelled) {
            return { stopReason: "cancelled" };
          }
          break;
        }

        if (
          session.emitRawSDKMessages &&
          shouldEmitRawMessage(session.emitRawSDKMessages, message)
        ) {
          await this.client.extNotification("_claude/sdkMessage", {
            sessionId: params.sessionId,
            message: message as Record<string, unknown>,
          });
        }

        switch (message.type) {
          case "system":
            switch (message.subtype) {
              case "init":
                break;
              case "status": {
                if (message.status === "compacting") {
                  compactionInProgress = true;
                  await this.client.sessionUpdate({
                    sessionId: message.session_id,
                    update: {
                      sessionUpdate: "agent_message_chunk",
                      content: { type: "text", text: "Compacting..." },
                    },
                  });
                } else if (message.compact_result === "success" && compactionInProgress) {
                  // The SDK signals manual `/compact` completion with a status
                  // message carrying `compact_result`, not the `compact_boundary`
                  // message (which only fires when there's content to compact).
                  compactionInProgress = false;
                  await this.client.sessionUpdate({
                    sessionId: message.session_id,
                    update: {
                      sessionUpdate: "agent_message_chunk",
                      content: { type: "text", text: "\n\nCompacting completed." },
                    },
                  });
                } else if (message.compact_result === "failed" && compactionInProgress) {
                  compactionInProgress = false;
                  const reason = message.compact_error ? `: ${message.compact_error}` : ".";
                  await this.client.sessionUpdate({
                    sessionId: message.session_id,
                    update: {
                      sessionUpdate: "agent_message_chunk",
                      content: { type: "text", text: `\n\nCompacting failed${reason}` },
                    },
                  });
                }
                break;
              }
              case "compact_boundary": {
                // Send used:0 immediately so the client doesn't keep showing
                // the stale pre-compaction context size until the next turn.
                //
                // This is a deliberate approximation: we don't know the exact
                // post-compaction token count (only the SDK's next API call
                // reveals that). But used:0 is directionally correct — context
                // just dropped dramatically — and the real value replaces it
                // within seconds when the next result message arrives.
                // The alternative (no update) leaves the client showing e.g.
                // "944k/1m" right after the user sees "Compacting completed",
                // which is confusing and wrong.
                //
                // The "Compacting completed." text is emitted from the `status`
                // handler (keyed on `compact_result`), not here, so the failure
                // path gets a message too.
                lastAssistantTotalUsage = 0;
                lastAssistantUsage = null;
                await this.client.sessionUpdate({
                  sessionId: message.session_id,
                  update: {
                    sessionUpdate: "usage_update",
                    used: 0,
                    size: reportedContextWindow(session),
                    ...withMeta(contextCompactionMeta(session)),
                  },
                });
                void this.refreshEngineContext(params.sessionId, 0);
                break;
              }
              case "local_command_output": {
                await this.client.sessionUpdate({
                  sessionId: message.session_id,
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    content: { type: "text", text: message.content },
                  },
                });
                break;
              }
              case "session_state_changed": {
                if (message.state === "idle") {
                  if (session.cancelled) {
                    stopReason = "cancelled";
                  }
                  // Forward the terminal reason as a structured PromptResponse
                  // field too (CONCEPTION §3 "and/or a structured prompt-result
                  // field"). Falls back to mapping the final stopReason if no
                  // result message captured it. A cancelled turn reports
                  // `cancelled` even when a pre-cancel result captured `end_turn`.
                  const endReason: LastTurnEndReason =
                    stopReason === "cancelled"
                      ? "cancelled"
                      : (lastTurnEndReason ??
                        (stopReason === "max_tokens"
                          ? "max_tokens"
                          : stopReason === "max_turn_requests"
                            ? "max_turns"
                            : "end_turn"));
                  // The re-read a `result` started must reach acpx INSIDE the turn: acpx
                  // records a usage_update through the prompt it belongs to. Bounded by
                  // ENGINE_REREAD_TIMEOUT_MS per read, so a hung read cannot wedge the turn.
                  await session.engineRefresh?.tail;
                  await sendCompleting(endReason);
                  return {
                    stopReason,
                    usage: sessionUsage(session),
                    _meta: {
                      [LAST_TURN_END_REASON_META_KEY]: endReason,
                      ...(promptId && { [PROMPT_ID_META_KEY]: promptId }),
                    },
                  };
                }
                break;
              }
              case "task_started": {
                await this.onBackgroundTaskStarted(
                  message.task_id,
                  message.tool_use_id,
                  params.sessionId,
                );
                if (message.tool_use_id) {
                  await this.onTeammateSpawned(
                    message.tool_use_id,
                    message.task_id,
                    message.description,
                    params.sessionId,
                  );
                }
                break;
              }
              case "task_progress": {
                await this.onTaskProgress(
                  message.tool_use_id,
                  message.task_id,
                  message.last_tool_name,
                  params.sessionId,
                );
                break;
              }
              case "task_notification": {
                await this.onTaskNotification(
                  message.tool_use_id,
                  message.task_id,
                  message.status,
                  params.sessionId,
                );
                break;
              }
              case "memory_recall": {
                const isSynthesis = message.mode === "synthesize";
                const locations = isSynthesis
                  ? []
                  : message.memories.map((m) => ({ path: m.path }));
                const content = isSynthesis
                  ? message.memories
                      .filter(
                        (m): m is (typeof message.memories)[number] & { content: string } =>
                          typeof m.content === "string",
                      )
                      .map((m) => ({
                        type: "content" as const,
                        content: { type: "text" as const, text: m.content },
                      }))
                  : [];
                const count = message.memories.length;
                const title = isSynthesis
                  ? "Recalled synthesized memory"
                  : `Recalled ${count} ${count === 1 ? "memory" : "memories"}`;
                await this.client.sessionUpdate({
                  sessionId: message.session_id,
                  update: {
                    sessionUpdate: "tool_call",
                    toolCallId: message.uuid,
                    title,
                    kind: "read",
                    status: "completed",
                    ...(locations.length > 0 && { locations }),
                    ...(content.length > 0 && { content }),
                    _meta: {
                      claudeCode: {
                        toolName: "memory_recall",
                        toolResponse: { mode: message.mode },
                      },
                    } satisfies ToolUpdateMeta,
                  },
                });
                break;
              }
              case "hook_started":
              case "hook_progress":
              case "hook_response":
              case "files_persisted":
              case "task_updated":
              case "elicitation_complete":
              case "plugin_install":
              case "notification":
              case "api_retry":
              case "mirror_error":
              case "permission_denied":
              case "commands_changed":
                // `commands_changed` (new in the bundled CC ≥2.1.157): the SDK
                // pushes the full slash-command list after a mid-session change
                // (e.g. skills discovered dynamically while working in a
                // subdirectory). We snapshot commands once at init and surface
                // them via `sendAvailableCommandsUpdate`; live re-sync of the
                // command palette is not yet wired through ACP, so this is an
                // intentional no-op. No client-visible regression — the init
                // command list stays valid; commands discovered mid-session
                // simply aren't advertised until the next session load.
                // Todo: process via status api: https://docs.claude.com/en/docs/claude-code/hooks#hook-output
                break;
              case "background_tasks_changed":
                await this.onBackgroundTasksChanged(message.tasks, params.sessionId);
                break;
              case "control_request_progress":
              case "model_refusal_no_fallback":
              case "worker_shutting_down":
              case "informational":
              case "session_writes_lost":
                // `session_writes_lost` (new in the bundled CC ≥2.1.322,
                // claude-agent-sdk 0.3.322): the CLI could not save transcript
                // lines or ~/.claude.json changes (disk full / quota), sent once at
                // exit and documented as safe to ignore. No ACP surface; no-op.
                //
                // New `system` subtypes surfaced by the bundled CC ≥2.1.219
                // (claude-agent-sdk 0.3.219). All are operational/progress
                // signals with no ACP surface today: `control_request_progress`
                // (permission-request progress pings), `model_refusal_no_fallback`
                // (a refusal the engine could NOT fall back from — distinct from
                // `model_refusal_fallback` above, which it recovered), worker
                // shutdown, and free-form informational
                // notices. Intentional no-op — keeping the switch exhaustive so a
                // future SDK subtype is a compile error, not a silent drop.
                break;
              case "model_refusal_fallback": {
                // New in the bundled CC ≥2.1.157. The active model refused this
                // turn and the SDK transparently fell back to another model
                // (`direction`: retry/revert/sticky). The refused partial was
                // already streamed to the client as append-only
                // `agent_message_chunk` text; `retracted_message_uuids` names the
                // SDK wire uuids the engine has now evicted so they aren't shown
                // as a real answer.
                //
                // The adapter streams assistant text WITHOUT exposing the SDK
                // wire uuids to the client, so a generic ACP client cannot today
                // key off `retracted_message_uuids` to evict the stale partial.
                // We therefore (a) log the fallback richly for operability — this
                // SDK drives every Claude session on the box, not just fable — and
                // (b) propagate the full retraction record out-of-band via an
                // `extNotification`, so a client that tracks message identity (or
                // a future adapter change that tags chunks with uuids) can act on
                // it. `extNotification` is non-invasive: clients that don't handle
                // the method ignore it, so there is no transcript pollution or
                // regression for existing clients.
                const retracted = message.retracted_message_uuids ?? [];
                this.logger.error(
                  `Session ${message.session_id}: model_refusal_fallback ` +
                    `(${message.direction}) ${message.original_model} -> ` +
                    `${message.fallback_model}` +
                    (message.api_refusal_category
                      ? ` [category: ${message.api_refusal_category}]`
                      : "") +
                    `; retracted ${retracted.length} message(s).`,
                );
                await this.client
                  .extNotification(MODEL_REFUSAL_FALLBACK_NOTIFICATION, {
                    sessionId: message.session_id,
                    direction: message.direction,
                    originalModel: message.original_model,
                    fallbackModel: message.fallback_model,
                    apiRefusalCategory: message.api_refusal_category ?? null,
                    apiRefusalExplanation: message.api_refusal_explanation ?? null,
                    retractedMessageUuids: retracted,
                    content: message.content,
                  })
                  .catch((err) => {
                    this.logger.error(
                      "Failed to forward model_refusal_fallback notification:",
                      err,
                    );
                  });
                break;
              }
              case "thinking_tokens": {
                // A running token-count *estimate* the SDK digests from thinking
                // pings (`estimated_tokens`) — not thinking text. On redacted-
                // thinking models (e.g. opus) it is the *only* progress signal:
                // the engine streams a signed thinking block but no plaintext.
                // Forward it as a throttled `_meta` hint (NOT thought text, and
                // coalesced because it fires per stream frame) so clients can
                // render a "thinking… ~N tokens" indicator. Non-redacted thinking
                // text still flows via the stream_event `thinking_delta` path
                // (see toAcpNotifications).
                const estimated = message.estimated_tokens;
                const now = Date.now();
                if (
                  estimated > lastThinkingTokensValue &&
                  (now - lastThinkingTokensAt >= THINKING_TOKENS_THROTTLE_MS ||
                    estimated - lastThinkingTokensValue >= THINKING_TOKENS_MIN_DELTA)
                ) {
                  lastThinkingTokensAt = now;
                  lastThinkingTokensValue = estimated;
                  await this.client.sessionUpdate({
                    sessionId: message.session_id,
                    update: {
                      sessionUpdate: "agent_thought_chunk",
                      content: { type: "text", text: "" },
                      _meta: { claudeCode: { thinkingTokens: estimated } },
                    },
                  });
                }
                break;
              }
              default:
                unreachable(message, this.logger);
                break;
            }
            break;
          case "result": {
            // Accumulate usage from this result
            session.accumulatedUsage.inputTokens += message.usage.input_tokens;
            session.accumulatedUsage.outputTokens += message.usage.output_tokens;
            session.accumulatedUsage.cachedReadTokens += message.usage.cache_read_input_tokens;
            session.accumulatedUsage.cachedWriteTokens += message.usage.cache_creation_input_tokens;

            const matchingModelUsage = lastAssistantModel
              ? getMatchingModelUsage(message.modelUsage, lastAssistantModel)
              : null;
            // Only overwrite when we have an authoritative value — a miss
            // (e.g. a turn with no top-level assistant message) would
            // otherwise discard the window learned on a prior turn and
            // leave the next prompt's mid-stream updates reporting 200k.
            // ⚠️ DO NOT drop the `contextFromEngine` guard. modelUsage says 1,000,000 for a
            // 1M model even while the engine compacts at a server-lowered 400,000 window
            // (brick 063fa47d MEASUREMENT.md): overwriting the engine's window here flips
            // `size` 400k → 1M → 400k on every turn. The engine re-read below decides instead.
            if (matchingModelUsage && session.contextFromEngine !== true) {
              session.contextWindowSize = matchingModelUsage.contextWindow;
              session.contextWindowConfirmed = true;
            }

            // Task-notification followups are autonomous work triggered by a
            // task-notification system message, not by the user's prompt.
            // They should not influence the user-turn lifecycle (stop reason,
            // slash-command output forwarding) but their cost is real.
            const isTaskNotification = message.origin?.kind === "task-notification";

            // Capture the terminal turn reason (CONCEPTION §3, D3) so it can be
            // forwarded to the client on the PromptResponse (and on the
            // usage_update of an error-completing result). Mirrors the stop
            // reasons the switch below derives.
            // Task-notification followups are autonomous and never set it.
            if (!isTaskNotification) {
              if (message.subtype === "success" || message.subtype === "error_during_execution") {
                lastTurnEndReason =
                  message.stop_reason === "max_tokens"
                    ? "max_tokens"
                    : message.is_error
                      ? "error"
                      : "end_turn";
              } else {
                // error_max_turns | error_max_budget_usd | error_max_structured_output_retries
                lastTurnEndReason = "max_turns";
              }
            }

            // A cancelled turn never throws from its result (see the break below).
            const completionError = session.cancelled
              ? null
              : resultCompletionError(message, lastAssistantError);

            // Send usage_update notification. The terminal turn reason rides in
            // `_meta` ONLY when this result completes the prompt by error (the
            // acpx-ui `used:0 + 'error'` sentinel). ⚠️ Do not put it back on
            // every result: a `result` ends one model loop, not the prompt —
            // background tasks re-drive the model inside the same prompt, and
            // acpx's turn watchdog cut those live turns 120 s after the marker
            // (brick a147982f, A1). The prompt's end is signalled by
            // PROMPT_LIFECYCLE_NOTIFICATION and the PromptResponse instead.
            if (lastAssistantTotalUsage !== null) {
              await this.client.sessionUpdate({
                sessionId: params.sessionId,
                update: {
                  sessionUpdate: "usage_update",
                  used: lastAssistantTotalUsage,
                  size: reportedContextWindow(session),
                  cost: {
                    amount: message.total_cost_usd,
                    currency: "USD",
                  },
                  ...withMeta({
                    ...(message.origin && { "_claude/origin": message.origin }),
                    ...(completionError &&
                      lastTurnEndReason && {
                        [LAST_TURN_END_REASON_META_KEY]: lastTurnEndReason,
                      }),
                    ...contextCompactionMeta(session),
                  }),
                },
              });
            }
            // The point can move between any two requests (lowered, raised, cleared): ask
            // the engine again; awaited before the turn reports idle.
            void this.refreshEngineContext(params.sessionId, lastAssistantTotalUsage ?? 0);

            if (session.cancelled) {
              if (!isTaskNotification) {
                stopReason = "cancelled";
              }
              break;
            }

            if (completionError) {
              throw completionError;
            }

            switch (message.subtype) {
              case "success": {
                if (message.stop_reason === "max_tokens") {
                  if (!isTaskNotification) {
                    stopReason = "max_tokens";
                  }
                  break;
                }
                // For local-only commands (no model invocation), the result
                // text is the command output — forward it to the client.
                // Task-notification followups never originate from a user
                // slash command, so skip the forwarding for them.
                if (isLocalOnlyCommand && !isTaskNotification) {
                  for (const notification of toAcpNotifications(
                    message.result,
                    "assistant",
                    params.sessionId,
                    this.toolUseCache,
                    this.client,
                    this.logger,
                    {
                      claudeUuid: message.uuid,
                    },
                  )) {
                    await this.client.sessionUpdate(notification);
                  }
                }
                break;
              }
              case "error_during_execution": {
                if (message.stop_reason === "max_tokens") {
                  if (!isTaskNotification) {
                    stopReason = "max_tokens";
                  }
                  break;
                }
                if (!isTaskNotification) {
                  stopReason = "end_turn";
                }
                break;
              }
              case "error_max_budget_usd":
              case "error_max_turns":
              case "error_max_structured_output_retries":
                if (!isTaskNotification) {
                  stopReason = "max_turn_requests";
                }
                break;
              default:
                unreachable(message, this.logger);
                break;
            }
            break;
          }
          case "stream_event": {
            if (
              message.parent_tool_use_id === null &&
              (message.event.type === "message_start" || message.event.type === "message_delta")
            ) {
              if (message.event.type === "message_start") {
                lastAssistantUsage = snapshotFromUsage(message.event.message.usage);
                const model = message.event.message.model;
                if (model && model !== "<synthetic>") {
                  lastAssistantModel = model;
                  // Only upgrade from the default — once a `result` has given
                  // us an authoritative window, trust it over the heuristic.
                  // Model switches invalidate the cached window via
                  // `syncSessionConfigState`, which resets us back to the
                  // default so this branch runs again for the new model.
                  if (session.contextWindowSize === DEFAULT_CONTEXT_WINDOW) {
                    const inferred = inferContextWindowFromModel(model);
                    if (inferred !== null) {
                      session.contextWindowSize = inferred;
                    }
                  }
                }
              } else {
                const usage = message.event.usage;
                const prev: Readonly<UsageSnapshot> = lastAssistantUsage ?? ZERO_USAGE;
                // Per Anthropic API, message_delta usage fields are *cumulative*;
                // nullable fields (input_tokens and the cache fields) fall back
                // to the prior snapshot when the server omits them from this
                // delta. Only output_tokens is guaranteed non-null.
                lastAssistantUsage = {
                  input_tokens: usage.input_tokens ?? prev.input_tokens,
                  output_tokens: usage.output_tokens,
                  cache_read_input_tokens:
                    usage.cache_read_input_tokens ?? prev.cache_read_input_tokens,
                  cache_creation_input_tokens:
                    usage.cache_creation_input_tokens ?? prev.cache_creation_input_tokens,
                };
              }

              const nextUsage = totalTokens(lastAssistantUsage);
              if (nextUsage !== lastAssistantTotalUsage) {
                lastAssistantTotalUsage = nextUsage;
                await this.client.sessionUpdate({
                  sessionId: params.sessionId,
                  update: {
                    sessionUpdate: "usage_update",
                    used: nextUsage,
                    size: reportedContextWindow(session),
                    ...withMeta(contextCompactionMeta(session)),
                  },
                });
              }
              // A lowered window is applied when the engine builds a request: it is readable
              // from the first `message_start` of a process (MEASUREMENT.md addendum), so a
              // resumed or respawned session learns it before it can compact inside the turn.
              if (message.event.type === "message_start") {
                void this.refreshEngineContext(params.sessionId, lastAssistantTotalUsage);
              }
            }
            for (const notification of streamEventToAcpNotifications(
              message,
              params.sessionId,
              this.toolUseCache,
              this.client,
              this.logger,
              {
                clientCapabilities: this.clientCapabilities,
                cwd: session.cwd,
                taskState: session.taskState,
                subagentCache: this.subagentCache,
              },
            )) {
              await this.client.sessionUpdate(notification);
            }
            break;
          }
          case "user":
          case "assistant": {
            if (session.cancelled) {
              break;
            }

            // Check for prompt replay
            if (message.type === "user" && "uuid" in message && message.uuid) {
              if (message.uuid === promptUuid) {
                break;
              }

              const pending = session.pendingMessages.get(message.uuid as string);
              if (pending) {
                pending.resolve(false);
                session.pendingMessages.delete(message.uuid as string);
                handedOff = true;
                // the current loop stops with end_turn,
                // the loop of the next prompt continues running
                return { stopReason: "end_turn", usage: sessionUsage(session) };
              }
              if ("isReplay" in message && message.isReplay) {
                // not pending or unrelated replay message
                break;
              }
            }

            // Snapshot the latest top-level assistant usage and model so the
            // next `result` can emit a usage_update tied to the right context
            // window. Subagent messages are excluded to keep the snapshot
            // aligned with what the user's current selection is producing.
            if (message.type === "assistant" && message.parent_tool_use_id === null) {
              lastAssistantUsage = snapshotFromUsage(message.message.usage);
              lastAssistantTotalUsage = totalTokens(lastAssistantUsage);
              if (message.message.model && message.message.model !== "<synthetic>") {
                lastAssistantModel = message.message.model;
              }
              if (message.error) {
                lastAssistantError = message.error;
              }
            }

            // Strip <command-*>/<local-command-stdout> markers and render any
            // remaining prose. Skill bodies and built-in slash commands (e.g.
            // /usage, /status, /model) arrive wrapped in these tags; pure-marker
            // payloads (e.g. /compact's malformed output) strip to null and are
            // skipped. Mirrors the replay path at replaySessionHistory.
            if (
              message.message.role !== "system" &&
              typeof message.message.content === "string" &&
              message.message.content.includes("<local-command-stdout>")
            ) {
              const stripped = stripLocalCommandMetadata(message.message.content);
              if (typeof stripped === "string") {
                for (const notification of toAcpNotifications(
                  stripped,
                  message.message.role,
                  params.sessionId,
                  this.toolUseCache,
                  this.client,
                  this.logger,
                  {
                    clientCapabilities: this.clientCapabilities,
                    parentToolUseId: message.parent_tool_use_id,
                    cwd: session.cwd,
                    taskState: session.taskState,
                    claudeUuid: message.uuid,
                  },
                )) {
                  await this.client.sessionUpdate(notification);
                }
              } else {
                this.logger.log(message.message.content);
              }
              break;
            }

            if (
              typeof message.message.content === "string" &&
              message.message.content.includes("<local-command-stderr>")
            ) {
              this.logger.error(message.message.content);
              break;
            }
            // Skip these user messages for now, since they seem to just be messages we don't want in the feed
            if (
              message.type === "user" &&
              (typeof message.message.content === "string" ||
                (Array.isArray(message.message.content) &&
                  message.message.content.length === 1 &&
                  message.message.content[0].type === "text"))
            ) {
              break;
            }
            if (message.message.role === "system") {
              break;
            }

            if (
              message.type === "assistant" &&
              message.message.model === "<synthetic>" &&
              Array.isArray(message.message.content) &&
              message.message.content.length === 1 &&
              message.message.content[0].type === "text" &&
              message.message.content[0].text.includes("Please run /login")
            ) {
              throw RequestError.authRequired();
            }

            const content =
              message.type === "assistant"
                ? // Handled by stream events above
                  message.message.content.filter(
                    (item) => !["text", "thinking"].includes(item.type),
                  )
                : message.message.content;

            for (const notification of toAcpNotifications(
              content,
              message.message.role,
              params.sessionId,
              this.toolUseCache,
              this.client,
              this.logger,
              {
                clientCapabilities: this.clientCapabilities,
                parentToolUseId: message.parent_tool_use_id,
                cwd: session.cwd,
                taskState: session.taskState,
                subagentCache: this.subagentCache,
                claudeUuid: message.uuid,
              },
            )) {
              await this.client.sessionUpdate(notification);
            }

            // Live-streamed text/thinking content is delivered early via
            // stream_event, before the real transcript uuid is known, so the
            // consolidated message above has that content filtered back out
            // and there is otherwise no notification where the correct uuid
            // and outgoing content coincide. Send a trailing, content-free
            // correction so acpx's last-write-wins claudeUuid stamping still
            // lands the real uuid on the Agent entry the streamed content
            // already populated.
            if (
              message.type === "assistant" &&
              message.message.content.some(
                (item) => item.type === "text" || item.type === "thinking",
              )
            ) {
              for (const notification of toAcpNotifications(
                "",
                "assistant",
                params.sessionId,
                this.toolUseCache,
                this.client,
                this.logger,
                {
                  clientCapabilities: this.clientCapabilities,
                  parentToolUseId: message.parent_tool_use_id,
                  cwd: session.cwd,
                  taskState: session.taskState,
                  subagentCache: this.subagentCache,
                  claudeUuid: message.uuid,
                },
              )) {
                await this.client.sessionUpdate(notification);
              }
            }
            break;
          }
          case "tool_progress":
          case "tool_use_summary":
          case "auth_status":
          case "prompt_suggestion":
          case "rate_limit_event":
          case "conversation_reset":
            // `conversation_reset` is new in the bundled CC ≥2.1.219
            // (claude-agent-sdk 0.3.219): the engine cleared its in-context
            // conversation (e.g. an auto-compaction/reset). No ACP surface today;
            // intentional no-op, kept explicit so the switch stays exhaustive.
            break;
          default:
            unreachable(message);
            break;
        }
      }
      throw new Error("Session did not end in result");
    } catch (error) {
      errored = true;
      // Every path below rejects the prompt. Signal it first, so a drain that
      // hangs still leaves the client an attributed signal to recover from.
      await sendCompleting("error");
      // A failed turn typically leaves a trailing `session_state_changed: idle`
      // (and possibly more) in the query iterator. If we don't drain it here,
      // the next prompt's first `query.next()` consumes that stale idle and
      // short-circuits to end_turn with zero usage
      // Bounded so a misbehaving SDK can't hang the next prompt indefinitely.
      try {
        await session.query.interrupt();
      } catch (drainErr) {
        this.logger.error(
          `Session ${params.sessionId}: failed to drain query after prompt error:`,
          drainErr,
        );
      }

      if (error instanceof RequestError || !(error instanceof Error)) {
        throw error;
      }
      const message = error.message;
      if (
        message.includes("ProcessTransport") ||
        message.includes("terminated process") ||
        message.includes("process exited with") ||
        message.includes("process terminated by signal") ||
        message.includes("Failed to write to process stdin")
      ) {
        this.logger.error(`Session ${params.sessionId}: Claude Agent process died: ${message}`);
        stopBackgroundTimer(session.backgroundTasks);
        session.settingsManager.dispose();
        session.input.end();
        delete this.sessions[params.sessionId];
        throw RequestError.internalError(
          undefined,
          "The Claude Agent process exited unexpectedly. Please start a new session.",
        );
      }
      // Attach a machine `errorKind` when the thrown error is recognisably a
      // quota, billing, or auth failure so ACP clients (e.g. acpx failover)
      // can dispatch without falling back to string matching.
      const thrownKind = errorKindFromThrown(error);
      if (thrownKind !== undefined) {
        throw RequestError.internalError({ errorKind: thrownKind }, error.message);
      }
      throw error;
    } finally {
      // Stop the turn no-activity timer for this prompt.
      clearInterval(noActivityTimer);
      // Always clear the resolve callback so the background loop switches to
      // idle mode (forwarding inter-turn activity) when this prompt exits.
      session.activePromptResolve = null;
      // This loop accepts no further message, so no later idle is this prompt's
      // own. Cleared here rather than beside each `promptRunning = false`: a
      // drain below keeps `promptRunning` set while it routes buffered messages
      // to idle handling, and a successor sets its own id when it takes over.
      session.activePromptId = undefined;

      if (!handedOff) {
        if (errored) {
          session.promptRunning = false;
          // The query stream was just drained — handing pending prompts or
          // buffered messages off onto it would let them race with the recovery.
          // Discard the buffer and cancel the pendings so each waiting prompt()
          // returns stopReason: "cancelled" and the client can decide to retry.
          session.pendingSdkMessages.length = 0;
          for (const pending of session.pendingMessages.values()) {
            pending.resolve(true);
          }
          session.pendingMessages.clear();
        } else {
          // Clean exit (idle-status return, or stream end without error). Drain
          // any messages the reader buffered after the loop stopped parking (A1
          // lifecycle rule): a buffered user-replay whose uuid matches a parked
          // prompt hands the stream to that prompt (same as the mid-loop handoff
          // at :1517) and leaves the rest of the buffer for its successor;
          // anything else is a genuine inter-turn update routed to idle handling.
          let drainedHandoff = false;
          while (session.pendingSdkMessages.length > 0) {
            const buffered = session.pendingSdkMessages.shift();
            if (!buffered) continue; // null sentinel — stream end, nothing to route
            if (
              buffered.type === "user" &&
              "uuid" in buffered &&
              buffered.uuid &&
              session.pendingMessages.has(buffered.uuid as string)
            ) {
              const uuid = buffered.uuid as string;
              const pending = session.pendingMessages.get(uuid)!;
              pending.resolve(false);
              session.pendingMessages.delete(uuid);
              // `drainedHandoff` (not `handedOff`) gates the promptRunning
              // clear below; the successor keeps ownership + the remaining buffer.
              drainedHandoff = true;
              break;
            }
            if (
              session.emitRawSDKMessages &&
              shouldEmitRawMessage(session.emitRawSDKMessages, buffered)
            ) {
              await this.client.extNotification("_claude/sdkMessage", {
                sessionId: params.sessionId,
                message: buffered as Record<string, unknown>,
              });
            }
            await this.handleIdleMessage(buffered, params.sessionId);
          }
          if (!drainedHandoff) {
            session.promptRunning = false;
            // Last-resort band-aid retained: if the loop finished without the
            // SDK replaying a still-parked prompt's message, release the oldest
            // so it doesn't get stuck.
            if (session.pendingMessages.size > 0) {
              const next = [...session.pendingMessages.entries()].sort(
                (a, b) => a[1].order - b[1].order,
              )[0];
              if (next) {
                next[1].resolve(false);
                session.pendingMessages.delete(next[0]);
              }
            }
          }
        }
      }
    }
  }

  async cancel(params: CancelNotification): Promise<void> {
    const session = this.sessions[params.sessionId];
    if (!session) {
      return;
    }
    session.cancelled = true;
    // brick 21b73df0 — the parked prompts are answered once Claude Code's interrupt receipt says which of their
    // messages it took back (below); taken out of the map now, so no handoff can resolve them meanwhile.
    const parked = [...session.pendingMessages.entries()];
    session.pendingMessages.clear();
    // Discard any buffered mid-await SDK messages (A1 lifecycle rule): cancel
    // throws away in-flight turn state, mirroring the query.interrupt() stale
    // stream-drain below. teardownSession() reaches this via cancel() too.
    session.pendingSdkMessages.length = 0;
    // Cancel hygiene (CONCEPTION §4.6): also unblock the ACTIVE prompt loop's
    // pending `nextMessage()` so it observes `cancelled`, returns
    // `{stopReason:'cancelled'}`, and clears `promptRunning` in its finally.
    // Without this the loop stays parked at `await nextMessage()` even after a
    // cancel, so `promptRunning` never clears and newly-parked prompts keep
    // ACCUMULATING — the wedge grows and stays undetectable. This does NOT
    // un-wedge the SDK child: the background reader loop is still stuck at
    // `query.next()` and `interrupt()` can't force it to yield, so the *next*
    // prompt would re-wedge. The guaranteed cure is an external force-restart.
    if (session.activePromptResolve) {
      const resolve = session.activePromptResolve;
      session.activePromptResolve = null;
      resolve(null);
    }
    await this.interruptWithdrawingParked(params.sessionId, session, parked);
  }

  /**
   * brick 21b73df0 — a person's Stop stops the running turn AND every prompt parked behind it.
   *
   * `prompt()` pushed each parked prompt's message into the SDK input before parking, so Claude Code holds it in its
   * own queue: answering the prompt `cancelled` alone left it there, and Claude Code ran it right after the
   * interrupt (measured: the steered tool call ran and its file was written seconds after the client read the turn
   * idle). `cancelQueued` makes the same interrupt remove those messages; the receipt's `cancelled` lists the uuids
   * Claude Code took back, and none of them runs. Each such prompt answers `cancelled` with `_meta.withdrawn: true`.
   * A parked prompt the receipt does not list (an older CLI ignores the option; a message already dequeued) answers a
   * plain `cancelled`, and the reader stops its turn if one starts (`discardWithdrawnTurnMessage`).
   *
   * ⚠️ Do NOT go back to a plain `interrupt()` here: the parked messages run again. And do not await the receipt
   * unbounded: a wedged CLI never answers, and the parked prompts would never return.
   * src/tests/cancel-withdraws-parked.test.ts covers both.
   */
  private async interruptWithdrawingParked(
    sessionId: string,
    session: Session,
    parked: Array<[string, { resolve: (cancelled: boolean) => void; order: number }]>,
  ): Promise<void> {
    // The option and the receipt's `cancelled` exist at runtime (SDK 0.3.322, capability `interrupt_cancel_queued_v1`)
    // but not in its typings, hence this one narrow view of the method.
    const interrupt = session.query.interrupt as unknown as (options: {
      cancelQueued: true;
    }) => Promise<{ still_queued?: string[]; cancelled?: string[] } | undefined>;
    if (
      parked.length > 0 &&
      session.cliCapabilities !== undefined &&
      !session.cliCapabilities.includes(CANCEL_QUEUED_CAPABILITY)
    ) {
      // Feature detection: this Claude Code ignores `cancelQueued`. The Stop still answers every parked prompt, and
      // the reader stops each one's turn once it starts — later, and without the `withdrawn` flag.
      this.logger.error(
        `Session ${sessionId}: Claude Code does not advertise ${CANCEL_QUEUED_CAPABILITY}; ` +
          `${parked.length} parked prompt(s) fall back to being stopped after they start`,
      );
    }
    // A mock (or a CLI) may answer synchronously, with a non-promise, or throw: normalise to one promise.
    let receiptPromise: Promise<{ still_queued?: string[]; cancelled?: string[] } | undefined>;
    try {
      receiptPromise = Promise.resolve(interrupt.call(session.query, { cancelQueued: true }));
    } catch (err) {
      receiptPromise = Promise.reject(err);
    }
    let taken: string[] = [];
    try {
      const receipt = await Promise.race([
        receiptPromise,
        new Promise<undefined>((resolve) => {
          setTimeout(() => resolve(undefined), WITHDRAW_RECEIPT_WAIT_MS).unref?.();
        }),
      ]);
      taken = Array.isArray(receipt?.cancelled) ? receipt.cancelled : [];
      if (parked.length > 0) {
        // brick 21b73df0 — the Stop's evidence: which parked prompts Claude Code took back.
        this.logger.log(
          `[claude-agent-acp] session ${sessionId}: Stop with ${parked.length} parked prompt(s); ` +
            `receipt ${receipt === undefined ? "none" : JSON.stringify({ cancelled: receipt.cancelled ?? null, still_queued: receipt.still_queued ?? null })}; ` +
            `withdrawn ${parked.filter(([uuid]) => taken.includes(uuid)).length}/${parked.length}`,
        );
      }
    } catch {
      // Re-raised below, once every parked prompt has its answer.
    } finally {
      for (const [uuid, pending] of parked) {
        if (taken.includes(uuid)) {
          (session.confirmedWithdrawnUuids ??= new Set()).add(uuid);
        } else {
          (session.withdrawnPromptUuids ??= new Set()).add(uuid);
        }
        pending.resolve(true);
      }
    }
    // As the plain `await query.interrupt()` did: a failed interrupt fails the cancel.
    await receiptPromise;
  }

  /** Cleanly tear down a session: cancel in-flight work, dispose resources,
   *  and remove it from the session map. */
  private async teardownSession(sessionId: string): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) {
      return;
    }
    await this.cancel({ sessionId });
    stopBackgroundTimer(session.backgroundTasks);
    session.settingsManager.dispose();
    session.abortController.abort();
    session.query.close();
    delete this.sessions[sessionId];
  }

  /** Tear down all active sessions. Called when the ACP connection closes. */
  async dispose(): Promise<void> {
    await Promise.all(Object.keys(this.sessions).map((id) => this.teardownSession(id)));
  }

  async closeSession(params: CloseSessionRequest): Promise<CloseSessionResponse> {
    if (!this.sessions[params.sessionId]) {
      throw new Error("Session not found");
    }
    await this.teardownSession(params.sessionId);
    return {};
  }

  async unstable_deleteSession(params: DeleteSessionRequest): Promise<DeleteSessionResponse> {
    // Tear down any active in-memory state first so the on-disk file isn't
    // recreated by an outstanding query writing to it.
    if (this.sessions[params.sessionId]) {
      await this.teardownSession(params.sessionId);
    }
    await deleteSession(params.sessionId);
    return {};
  }

  async unstable_setSessionModel(
    params: SetSessionModelRequest,
  ): Promise<SetSessionModelResponse | void> {
    const session = await this.resolveSessionForConfigOp(params.sessionId);
    if (!session) {
      throw new Error("Session not found");
    }
    // Resolve aliases (e.g. "opus", "opus[1m]") to canonical model IDs so
    // downstream lookups in modelInfos succeed and the effort option isn't
    // silently dropped.
    const resolved = resolveModelPreference(session.modelInfos, params.modelId);
    const modelId = resolved?.value ?? params.modelId;
    // Re-attach an explicit `[1m]` context hint the base ModelInfo dropped, so
    // the binary receives e.g. "sonnet[1m]" (strips the suffix + enables the
    // long-context beta) instead of the stripped "sonnet" (which runs at 200k).
    // Storing the `[1m]` form as currentModelId also makes the reported window
    // 1M (inferContextWindowFromModel matches `\b1m\b`) and keeps the alias in
    // the advertised set so acpx's exact-string replay gate accepts it on
    // resume. A plain pick (no hint) is returned untouched.
    const runModelId = effectiveRunModelId(params.modelId, modelId);
    // When the selection is the synthesized box-default entry, the literal
    // string "default" is NOT a real SDK model id — map it to the SDK's
    // documented "use the default" (`setModel(undefined)`), the same reset the
    // box-default path in getAvailableModels uses. A CONCRETE model
    // (sonnet/haiku/opus/fable/...) still applies that exact value. We persist
    // the resume-safe "default" id either way, never `undefined`.
    const isBoxDefault =
      resolved?.value === "default" || params.modelId === "" || params.modelId === "default";
    await session.query.setModel(isBoxDefault ? undefined : runModelId);
    await this.updateConfigOption(params.sessionId, "model", runModelId);
  }

  async setSessionMode(params: SetSessionModeRequest): Promise<SetSessionModeResponse> {
    if (!(await this.resolveSessionForConfigOp(params.sessionId))) {
      throw new Error("Session not found");
    }

    await this.applySessionMode(params.sessionId, params.modeId);
    await this.updateConfigOption(params.sessionId, "mode", params.modeId);
    return {};
  }

  async setSessionConfigOption(
    params: SetSessionConfigOptionRequest,
  ): Promise<SetSessionConfigOptionResponse> {
    const session = await this.resolveSessionForConfigOp(params.sessionId);
    if (!session) {
      throw new Error("Session not found");
    }
    if (typeof params.value !== "string") {
      throw new Error(`Invalid value for config option ${params.configId}: ${params.value}`);
    }

    const option = session.configOptions.find((o) => o.id === params.configId);
    if (!option) {
      // Tolerance guard for the RESUME race (brick c1cde4bd): on session/resume
      // currentModelId is transiently the box-default (non-effort-capable) while
      // acpx fires set_config_option{effort} before set_model(fable) settles.
      // buildConfigOptions therefore produces no effort entry; the lookup above
      // returns undefined; the plain throw below surfaces as an internal error.
      // Instead: when configId is "effort", accept any valid ladder level that
      // any advertised model supports, apply it to the SDK, and synthesize the
      // option so configOptions stays coherent.  Keep the hard throw for
      // genuinely-unknown ids (mode/model typos).
      if (params.configId === "effort") {
        const advertisedLevels: string[] = Array.from(
          new Set(
            session.modelInfos
              .filter((m) => m.supportsEffort)
              .flatMap((m) => m.supportedEffortLevels ?? []),
          ),
        );
        // Fall back to the canonical injected-model ladder when no effort-capable
        // model is in modelInfos yet (worst-case race: modelInfos not yet updated).
        const validLevels =
          advertisedLevels.length > 0 ? advertisedLevels : [...INJECTED_MODEL_EFFORT_LEVELS];
        const isValid =
          params.value === "default" || (validLevels as string[]).includes(params.value);
        if (!isValid) {
          throw new Error(`Invalid value for config option effort: ${params.value}`);
        }
        await applyEffortToSdk(session.query, params.value);
        session.configOptions = [
          ...session.configOptions,
          {
            type: "select" as const,
            id: "effort",
            name: "Effort",
            description: "Available effort levels for this model",
            category: "thought_level",
            currentValue: params.value,
            options: [
              { value: "default", name: "Default" },
              ...validLevels.map((level) => ({
                value: level,
                name: level
                  .split(/[_-]/)
                  .map((part) => (part ? part.charAt(0).toUpperCase() + part.slice(1) : part))
                  .join(" "),
              })),
            ],
          },
        ];
        return { configOptions: session.configOptions };
      }
      throw new Error(`Unknown config option: ${params.configId}`);
    }

    const allValues =
      "options" in option && Array.isArray(option.options)
        ? option.options.flatMap((o) => ("options" in o ? o.options : [o]))
        : [];
    let validValue = allValues.find((o) => o.value === params.value);

    // For model options, fall back to resolveModelPreference when the exact
    // value doesn't match.  This lets callers use human-friendly aliases like
    // "opus" or "sonnet" instead of full model IDs like "claude-opus-4-6".
    if (!validValue && params.configId === "model") {
      const modelInfos: ModelInfo[] = allValues.map((o) => ({
        value: o.value,
        displayName: o.name,
        description: o.description ?? "",
      }));
      const resolved = resolveModelPreference(modelInfos, params.value);
      if (resolved) {
        validValue = allValues.find((o) => o.value === resolved.value);
      }
    }

    if (!validValue) {
      throw new Error(`Invalid value for config option ${params.configId}: ${params.value}`);
    }

    // Use the canonical option value so downstream code always receives the
    // model ID rather than the caller-supplied alias.
    const resolvedValue = validValue.value;
    // Preserve an explicit `[1m]` context hint on a model pick — same rationale
    // as unstable_setSessionModel: the resolved option value is the stripped
    // base ("sonnet"), so forwarding it verbatim would run 200k despite a
    // "sonnet[1m]" request. Re-attach the hint for the value applied to the SDK
    // and stored as currentModelId; non-model options are unaffected.
    const appliedValue =
      params.configId === "model"
        ? effectiveRunModelId(params.value, resolvedValue)
        : resolvedValue;

    if (params.configId === "mode") {
      await this.applySessionMode(params.sessionId, appliedValue);
      await this.client.sessionUpdate({
        sessionId: params.sessionId,
        update: {
          sessionUpdate: "current_mode_update",
          currentModeId: appliedValue,
        },
      });
    } else if (params.configId === "model") {
      await this.sessions[params.sessionId].query.setModel(appliedValue);
    }
    // Effort SDK sync is handled inside applyConfigOptionValue so that direct
    // effort changes and effort changes induced by a model switch go through
    // the same path.
    //
    // `outputStyle` (brick 4d16ab8b A7/A9) deliberately adds NO branch here.
    // Both halves it needs already exist generically and must stay that way:
    //   • VALIDATION — the `validValue` lookup above rejects any value outside
    //     the advertised `options`, i.e. outside the harness's own
    //     `available_output_styles`. This is OUR guard and the only one there
    //     is: Claude Code itself accepts an unknown style name and echoes it
    //     back as active (measured, PROBES P3), so without this the CLI, the
    //     record and the header would all claim a style the session does not
    //     have. `setSessionConfigOption(outputStyle, "NoSuchStyle")` MUST throw.
    //   • UNSUPPORTED AGENT — when the harness advertised no styles there is no
    //     `outputStyle` entry, so the `!option` guard above throws
    //     "Unknown config option: outputStyle". That refusal IS the honest
    //     degradation contract; do not add a tolerance branch for it the way
    //     `effort` has one (effort's exists for a resume race, not for this).
    // The value is then recorded — and deliberately NOT applied to the live
    // query — by `applyConfigOptionValue`; read its comment before changing it.

    await this.applyConfigOptionValue(params.sessionId, session, params.configId, appliedValue);

    return { configOptions: session.configOptions };
  }

  private async applySessionMode(sessionId: string, modeId: string): Promise<void> {
    switch (modeId) {
      case "auto":
      case "default":
      case "acceptEdits":
      case "bypassPermissions":
      case "dontAsk":
      case "plan":
        break;
      default:
        throw new Error("Invalid Mode");
    }

    const session = this.sessions[sessionId];
    if (!session) {
      throw new Error("Session not found");
    }
    if (!session.modes.availableModes.some((mode) => mode.id === modeId)) {
      throw new Error(`Mode ${modeId} is not available in this session`);
    }

    try {
      await session.query.setPermissionMode(modeId);
    } catch (error) {
      if (error instanceof Error) {
        if (!error.message) {
          error.message = "Invalid Mode";
        }
        throw error;
      } else {
        // eslint-disable-next-line preserve-caught-error
        throw new Error("Invalid Mode");
      }
    }
  }

  private async replaySessionHistory(sessionId: string): Promise<void> {
    const toolUseCache: ToolUseCache = {};
    const messages = await getSessionMessages(sessionId);

    for (const message of messages) {
      // @ts-expect-error - untyped in SDK but we handle all of these
      let content: unknown = message.message.content;
      // @ts-expect-error - untyped in SDK but we handle all of these
      if (message.message.role === "user") {
        content = stripLocalCommandMetadata(content);
        if (content === null) continue;
      }

      for (const notification of toAcpNotifications(
        // @ts-expect-error - untyped in SDK but we handle all of these
        content,
        // @ts-expect-error - untyped in SDK but we handle all of these
        message.message.role,
        sessionId,
        toolUseCache,
        this.client,
        this.logger,
        {
          registerHooks: false,
          clientCapabilities: this.clientCapabilities,
          cwd: this.sessions[sessionId]?.cwd,
          taskState: this.sessions[sessionId]?.taskState,
          claudeUuid: message.uuid,
        },
      )) {
        await this.client.sessionUpdate(notification);
      }
    }
  }

  async readTextFile(params: ReadTextFileRequest): Promise<ReadTextFileResponse> {
    const response = await this.client.readTextFile(params);
    return response;
  }

  async writeTextFile(params: WriteTextFileRequest): Promise<WriteTextFileResponse> {
    const response = await this.client.writeTextFile(params);
    return response;
  }

  canUseTool(sessionId: string): CanUseTool {
    return async (toolName, toolInput, { signal, suggestions, toolUseID }) => {
      const alwaysAllowLabel = describeAlwaysAllow(suggestions, toolName);
      const supportsTerminalOutput = this.clientCapabilities?._meta?.["terminal_output"] === true;
      const session = this.sessions[sessionId];
      if (!session) {
        return {
          behavior: "deny",
          message: "Session not found",
        };
      }
      // brick 21b73df0 — a withdrawn prompt's turn (the person stopped it) never runs a tool, even if a tool use
      // reaches this point before the interrupt lands.
      if (session.discardingWithdrawnTurn) {
        return { behavior: "deny", message: "The user stopped this turn.", interrupt: true };
      }

      if (toolName === "ExitPlanMode") {
        const optionsAll: PermissionOption[] = [
          { kind: "allow_always", name: 'Yes, and use "auto" mode', optionId: "auto" },
          {
            kind: "allow_always",
            name: "Yes, and auto-accept edits",
            optionId: "acceptEdits",
          },
          { kind: "allow_once", name: "Yes, and manually approve edits", optionId: "default" },
          { kind: "reject_once", name: "No, keep planning", optionId: "plan" },
        ];
        if (ALLOW_BYPASS) {
          optionsAll.unshift({
            kind: "allow_always",
            name: "Yes, and bypass permissions",
            optionId: "bypassPermissions",
          });
        }
        // Filter against the session's currently-advertised modes so we never
        // present options the active model can't honor (e.g. `auto` on Haiku).
        // `bypassPermissions` is already covered by `availableModes` via
        // `buildAvailableModes`/`ALLOW_BYPASS`. The `plan` option is a
        // "keep planning" reject path; it's always present in `availableModes`.
        const options = optionsAll.filter((o) =>
          session.modes.availableModes.some((m) => m.id === o.optionId),
        );

        const response = await this.client.requestPermission({
          options,
          sessionId,
          toolCall: {
            toolCallId: toolUseID,
            rawInput: toolInput,
            ...toolInfoFromToolUse(
              { name: toolName, input: toolInput, id: toolUseID },
              supportsTerminalOutput,
              session?.cwd,
            ),
          },
        });

        if (signal.aborted || response.outcome?.outcome === "cancelled") {
          throw new Error("Tool use aborted");
        }
        const selectedMode =
          response.outcome?.outcome === "selected" ? response.outcome.optionId : undefined;
        const selectedModeWasOffered = options.some((option) => option.optionId === selectedMode);
        if (
          selectedModeWasOffered &&
          (selectedMode === "default" ||
            selectedMode === "acceptEdits" ||
            selectedMode === "auto" ||
            selectedMode === "bypassPermissions")
        ) {
          await this.client.sessionUpdate({
            sessionId,
            update: {
              sessionUpdate: "current_mode_update",
              currentModeId: selectedMode,
            },
          });
          await this.updateConfigOption(sessionId, "mode", selectedMode);

          return {
            behavior: "allow",
            updatedInput: toolInput,
            updatedPermissions: suggestions ?? [
              { type: "setMode", mode: selectedMode, destination: "session" },
            ],
          };
        } else {
          return {
            behavior: "deny",
            message: "User rejected request to exit plan mode.",
          };
        }
      }

      if (session.modes.currentModeId === "bypassPermissions") {
        return {
          behavior: "allow",
          updatedInput: toolInput,
          updatedPermissions: suggestions ?? [
            { type: "addRules", rules: [{ toolName }], behavior: "allow", destination: "session" },
          ],
        };
      }

      const response = await this.client.requestPermission({
        options: [
          {
            kind: "allow_always",
            name: alwaysAllowLabel,
            optionId: "allow_always",
          },
          { kind: "allow_once", name: "Allow", optionId: "allow" },
          { kind: "reject_once", name: "Reject", optionId: "reject" },
        ],
        sessionId,
        toolCall: {
          toolCallId: toolUseID,
          rawInput: toolInput,
          ...toolInfoFromToolUse(
            { name: toolName, input: toolInput, id: toolUseID },
            supportsTerminalOutput,
            session?.cwd,
          ),
        },
      });
      if (signal.aborted || response.outcome?.outcome === "cancelled") {
        throw new Error("Tool use aborted");
      }
      if (
        response.outcome?.outcome === "selected" &&
        (response.outcome.optionId === "allow" || response.outcome.optionId === "allow_always")
      ) {
        // If Claude Code has suggestions, it will update their settings already
        if (response.outcome.optionId === "allow_always") {
          return {
            behavior: "allow",
            updatedInput: toolInput,
            updatedPermissions: suggestions ?? [
              {
                type: "addRules",
                rules: [{ toolName }],
                behavior: "allow",
                destination: "session",
              },
            ],
          };
        }
        return {
          behavior: "allow",
          updatedInput: toolInput,
        };
      } else {
        return {
          behavior: "deny",
          message: "User refused permission to run tool",
        };
      }
    };
  }

  /**
   * Read the window and the compaction point from the ENGINE and report them (brick
   * 4f3fa88c): one `usage_update` carrying the engine's window as `size`, its current fill
   * as `used`, and the compaction point in `_meta`. Every later `usage_update` carries the
   * same window and point, so a client knows both from the first second of a session.
   *
   * A failed read leaves the window UNKNOWN (reported 0) until a `result` confirms it —
   * never a guess. Never throws: this is enrichment and must not cost a session anything.
   */
  private async sendEngineContextUpdate(sessionId: string): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return;
    let usage: SDKControlGetContextUsageResponse;
    try {
      usage = await session.query.getContextUsage({ detail: "summary" });
    } catch (error) {
      this.logger.error(
        `[claude-agent-acp] getContextUsage failed for ${sessionId}; context window stays unknown: ${String(error)}`,
      );
      return;
    }
    const engine = engineContextFromUsage(usage);
    if (!engine || this.sessions[sessionId] !== session) return;
    session.contextWindowSize = engine.window;
    session.contextWindowConfirmed = true;
    session.autoCompactAt = engine.compactAt;
    session.contextFromEngine = true;
    await this.client.sessionUpdate({
      sessionId,
      update: {
        sessionUpdate: "usage_update",
        used: usage.totalTokens,
        size: reportedContextWindow(session),
        ...withMeta(contextCompactionMeta(session)),
      },
    });
  }

  /**
   * Ask the engine again where it compacts, and report it ONLY IF IT CHANGED (brick 063fa47d).
   * The point moves after session start: Claude Code applies a server-lowered auto window
   * (1M model: 967,000 → 367,000) when it builds the first request of a process, and can
   * later raise or clear it — so this runs on every top-level `message_start`, every `result`
   * and every `compact_boundary`. Serialized per session; a call made while one is waiting to
   * start joins it. Never throws.
   *
   * A failed or timed-out re-read reports UNKNOWN (size 0, no point), never the last value:
   * the point is exactly the number known to move between two reads, so after a failed read
   * the last one is no longer live (Daniel, 7f61daf9 DECISION.md: unknown ⇒ 0, never a
   * guess). Only what the engine itself said is retracted — a session whose window came from
   * a `result` alone (the engine never answered) is left as it was.
   */
  private refreshEngineContext(sessionId: string, usedIfUnknown: number): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return Promise.resolve();
    const refresh = (session.engineRefresh ??= {
      tail: Promise.resolve(),
      queued: false,
      usedIfUnknown,
    });
    refresh.usedIfUnknown = usedIfUnknown;
    if (refresh.queued) return refresh.tail;
    refresh.queued = true;
    refresh.tail = refresh.tail.then(async () => {
      refresh.queued = false;
      try {
        await this.rereadEngineContext(sessionId, session, refresh);
      } catch (error) {
        this.logger.error(`[claude-agent-acp] engine context re-read failed: ${String(error)}`);
      }
    });
    return refresh.tail;
  }

  private async rereadEngineContext(
    sessionId: string,
    session: Session,
    refresh: { usedIfUnknown: number },
  ): Promise<void> {
    let usage: SDKControlGetContextUsageResponse | undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      usage = await Promise.race([
        session.query.getContextUsage({ detail: "summary" }),
        new Promise<never>((_, reject) => {
          timer = setTimeout(
            () => reject(new Error(`no answer in ${this.engineRereadTimeoutMs} ms`)),
            this.engineRereadTimeoutMs,
          );
        }),
      ]);
    } catch (error) {
      this.logger.error(
        `[claude-agent-acp] getContextUsage re-read failed for ${sessionId}: ${String(error)}`,
      );
    } finally {
      clearTimeout(timer);
    }
    if (this.sessions[sessionId] !== session) return;
    const engine = usage ? engineContextFromUsage(usage) : undefined;
    if (!usage || !engine) {
      if (session.contextFromEngine !== true) return;
      const wasKnown =
        session.contextWindowConfirmed === true || typeof session.autoCompactAt === "number";
      session.contextWindowConfirmed = false;
      session.autoCompactAt = undefined;
      if (!wasKnown) return;
      await this.client.sessionUpdate({
        sessionId,
        update: { sessionUpdate: "usage_update", used: refresh.usedIfUnknown, size: 0 },
      });
      return;
    }
    const changed =
      session.contextFromEngine !== true ||
      session.contextWindowConfirmed !== true ||
      session.contextWindowSize !== engine.window ||
      session.autoCompactAt !== engine.compactAt;
    session.contextWindowSize = engine.window;
    session.contextWindowConfirmed = true;
    session.autoCompactAt = engine.compactAt;
    session.contextFromEngine = true;
    if (!changed) return;
    await this.client.sessionUpdate({
      sessionId,
      update: {
        sessionUpdate: "usage_update",
        used: usage.totalTokens,
        size: reportedContextWindow(session),
        ...withMeta(contextCompactionMeta(session)),
      },
    });
  }

  private async sendAvailableCommandsUpdate(sessionId: string): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return;
    const commands = await session.query.supportedCommands();
    await this.client.sessionUpdate({
      sessionId,
      update: {
        sessionUpdate: "available_commands_update",
        availableCommands: getAvailableSlashCommands(commands),
      },
    });
  }

  private async updateConfigOption(
    sessionId: string,
    configId: string,
    value: string,
  ): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return;

    await this.applyConfigOptionValue(sessionId, session, configId, value);

    await this.client.sessionUpdate({
      sessionId,
      update: {
        sessionUpdate: "config_option_update",
        configOptions: session.configOptions,
      },
    });
  }

  private async applyConfigOptionValue(
    sessionId: string,
    session: Session,
    configId: string,
    value: string,
  ): Promise<void> {
    if (configId === "mode") {
      session.modes = { ...session.modes, currentModeId: value };
      session.configOptions = session.configOptions.map((o) =>
        o.id === configId && typeof o.currentValue === "string" ? { ...o, currentValue: value } : o,
      );
    } else if (configId === "model") {
      // Resolve the new model's `ModelInfo` once: its `description` feeds the
      // context-window heuristic below, and `supportsAutoMode` the mode clamp.
      // Tolerate a `[1m]` hint on `value` that the base entry lacks (mid-session
      // switch to "sonnet[1m]" when modelInfos holds only the base "sonnet").
      const newModelInfo = findModelInfoById(session.modelInfos, value);
      if (session.models.currentModelId !== value) {
        // The cached context window was learned for the previous model; reset
        // to the new model's window. If we have an authoritative window
        // restored from a prior run (fix A) FOR THIS model, use it — a resume
        // advertises one model then replays the pinned one, and without this
        // the switch would clobber the restored 1M back to the plain-alias
        // heuristic (200k). Otherwise fall back to the heuristic (passing the
        // description so the 1M-context `default` is told apart from plain
        // `opus`, which share a base model id), else DEFAULT.
        session.contextWindowSize =
          session.restoredContextWindow?.modelId === value
            ? session.restoredContextWindow.size
            : (inferContextWindowFromModel(value, newModelInfo?.description) ??
              DEFAULT_CONTEXT_WINDOW);
        // The engine's window and compaction point were read for the PREVIOUS model:
        // unknown until it is asked again, right after this switch (brick 4f3fa88c).
        session.contextWindowConfirmed = false;
        session.autoCompactAt = undefined;
        setTimeout(() => void this.sendEngineContextUpdate(sessionId), 0);
      }
      session.models = { ...session.models, currentModelId: value };

      // Recompute availableModes for the new model and clamp the current
      // mode if the SDK no longer offers it (today: "auto" on Haiku).
      // `ModelInfo.supportsAutoMode` is the canonical SDK signal.
      const newAvailableModes = buildAvailableModes(newModelInfo);
      // Capture BEFORE mutating session.modes so the log message reflects
      // the invalidated mode rather than "default".
      const previousModeId = session.modes.currentModeId;
      let modeDowngraded = false;
      if (!newAvailableModes.some((m) => m.id === previousModeId)) {
        session.modes = {
          availableModes: newAvailableModes,
          currentModeId: "default",
        };
        try {
          await session.query.setPermissionMode("default");
        } catch (err) {
          // Failing the entire model switch over a bookkeeping sync error is
          // worse UX than logging and continuing; the user explicitly asked
          // to change models. The next setPermissionMode from the user will
          // either succeed or surface a fresh error.
          this.logger.error(
            `Failed to sync permissionMode to "default" after model switch invalidated "${previousModeId}":`,
            err,
          );
        }
        modeDowngraded = true;
      } else {
        session.modes = { ...session.modes, availableModes: newAvailableModes };
      }

      // Rebuild config options since effort levels depend on the selected model
      const effortOpt = session.configOptions.find((o) => o.id === "effort");
      const currentEffort =
        typeof effortOpt?.currentValue === "string" ? effortOpt.currentValue : undefined;
      // Carry the output style through the rebuild. `buildConfigOptions`
      // reconstructs the whole list, so an option not passed back in is DROPPED
      // — a model switch would otherwise silently un-advertise the style and
      // every layer above would read the session as no longer supporting one.
      const outputStyleOpt = session.configOptions.find((o) => o.id === OUTPUT_STYLE_CONFIG_ID);
      const currentOutputStyle =
        typeof outputStyleOpt?.currentValue === "string" ? outputStyleOpt.currentValue : undefined;
      session.configOptions = buildConfigOptions(
        session.modes,
        session.models,
        session.modelInfos,
        currentEffort,
        { current: currentOutputStyle, available: session.availableOutputStyles },
      );

      // Sync effort with the SDK if it changed after the model switch
      const newEffortOpt = session.configOptions.find((o) => o.id === "effort");
      const newEffort =
        typeof newEffortOpt?.currentValue === "string" ? newEffortOpt.currentValue : undefined;
      if (newEffort !== currentEffort) {
        await applyEffortToSdk(session.query, newEffort);
      }

      // Emit current_mode_update only after session.modes AND
      // session.configOptions have been fully reconciled. This way, a failure
      // in the configOptions/effort rebuild above can't leave the client with
      // a clamped currentModeId but stale configOptions, and the notification
      // still precedes the caller's config_option_update so order-sensitive
      // clients update currentModeId before re-rendering the option list.
      if (modeDowngraded) {
        await this.client.sessionUpdate({
          sessionId,
          update: {
            sessionUpdate: "current_mode_update",
            currentModeId: "default",
          },
        });
      }
    } else {
      session.configOptions = session.configOptions.map((o) =>
        o.id === configId && typeof o.currentValue === "string" ? { ...o, currentValue: value } : o,
      );
      if (configId === "effort") {
        await applyEffortToSdk(session.query, value);
      }
      // ⚠️⚠️ DO NOT ADD AN `outputStyle` BRANCH BESIDE THE `effort` ONE ABOVE.
      // It looks exactly like the missing piece. It is the DEFECT.
      // (brick 4d16ab8b A6/A7 · R-6 inversion #1 of 3.)
      //
      // Output style is otherwise a faithful copy of `effort`, and effort DOES
      // apply live (`applyEffortToSdk`) — so writing
      // `applyOutputStyleToSdk(session.query, value)` here is what a careful
      // implementer copying the precedent will reach for. What it produces was
      // measured (brick 4b2844f6, controls both ways): the CONFIG moves, the
      // per-turn reminder moves — and the SYSTEM PROMPT stays FROZEN. The
      // reminder carries the style's NAME plus "Remember to follow the specific
      // guidelines for this style", never the style's INSTRUCTIONS, which live
      // only in the system prompt. The model is then told it is operating in a
      // style it has never been shown. That is not a no-op a warning label can
      // cover; it is strictly WORSE than doing nothing, and no UI copy makes it
      // honest.
      //
      // Updating `session.configOptions` above IS the whole job here. The style
      // binds when acpx recycles the queue owner and the session resumes
      // through `createSession` with the new value in its creation settings —
      // a resume rebuilds the system prompt while preserving the conversation
      // (measured: turn 2 adopts the style AND recalls turn 1, `session_id`
      // unchanged; the negative control isolates the style as the cause).
      //
      // ⚠️ WHAT ACTUALLY HOLDS THIS LINE — corrected after an independent
      // test-engineer falsified the earlier wording (brick 06af483a). This
      // comment used to claim the forbidden state was "unreachable BY
      // CONSTRUCTION, because the call that reaches it does not exist". THAT
      // WAS FALSE, and it was the most dangerous sentence in the file, because
      // a reader would have trusted it INSTEAD of reading the code:
      // `query.applyFlagSettings` is a GENERIC SDK method with no key allowlist
      // (as the paragraph below says), so it is always available. Declining to
      // write an `applyOutputStyleToSdk` wrapper removes a CONVENIENCE, never
      // the capability.
      //
      // What holds the line is TESTS, at both sites where the call can be
      // written: `R-6 #1 ... NEVER pushes the style into the live query` here,
      // and `R-6 #1 at the createSession/A8 site` there — each with a positive
      // control proving the spy sees the call it forbids. If you are about to
      // write the forbidden call, a test will stop you. Nothing else will.
      //
      // Two apply paths exist and neither is ours: the SDK `applyFlagSettings`
      // has no key allowlist (it would accept `outputStyle` and cause the above),
      // while the REPL / Remote-Control bridge hard-allowlists
      // `apply_flag_settings` to {effortLevel, ultracode} and REJECTS
      // `outputStyle` outright. Do not "fix" this comment by reaching for the
      // bridge either. (A6b.)
      //
      // Nor confirm a style by reading `output_style` back (R-6 inversion #3):
      // that echo lies in both directions — unvalidated on the way in (an
      // unknown name is accepted and echoed, PROBES P3) and disconnected from
      // behaviour on the way out (this very freeze). The trustworthy signal is
      // that a fresh resume carried the value in its creation settings.
    }
  }

  /**
   * Resolve the in-memory session for a per-session config op (set_model /
   * set_mode / set_config_option), lazily resuming a forked session that acpx
   * minted out-of-band and never registered here (see `lastForkContext`).
   *
   * acpx's Claude copy path replaces our fork id with its own durable forked
   * transcript id, then calls these ops on that id over the same connection
   * with no preceding `session/resume`. The durable transcript exists on disk,
   * so we resume it here using the originating fork's cwd/mcpServers/_meta.
   *
   * Returns undefined only for a genuinely-unknown id (no `lastForkContext`) —
   * callers surface the usual "Session not found", so that case behaves as
   * before. But when a lazy resume-from-disk actually THROWS, we now re-throw
   * the underlying error instead of collapsing it to undefined. Previously the
   * throw was swallowed and callers reported an opaque "Session not found",
   * hiding the real reason — which made non-default-model fork creation fail
   * with no diagnosable cause (fork brick 29efbe0c). Surfacing the error lets it
   * reach acpx/the UI.
   */
  private async resolveSessionForConfigOp(sessionId: string): Promise<Session | undefined> {
    const existing = this.sessions[sessionId];
    if (existing) {
      return existing;
    }
    const ctx = this.lastForkContext;
    if (!ctx) {
      return undefined;
    }
    try {
      // TODO(fork brick 29efbe0c, staging step-0): `ctx.cwd` is the fork
      // *request* cwd. For a cross-cwd Claude copy that is the SOURCE cwd, while
      // acpx materializes the durable transcript at the DESTINATION cwd — so this
      // resume can look in the wrong project dir (candidate cause "B1"). Not
      // changed here because it is unconfirmed: the staging step-0 adapter log
      // (this catch's error line) must first show whether the throw is B1 (cwd),
      // B2 (config-dir/subscription) or B3 (transcript not resumable). Do not
      // guess the cwd change before that evidence.
      await this.getOrCreateSession({
        sessionId,
        cwd: ctx.cwd,
        mcpServers: ctx.mcpServers,
        additionalDirectories: ctx.additionalDirectories,
        _meta: ctx._meta,
      });
    } catch (error) {
      this.logger.error(`Session ${sessionId}: lazy resume of forked session failed:`, error);
      const detail = error instanceof Error ? error.message : String(error);
      throw RequestError.internalError(
        undefined,
        `Failed to resume forked session ${sessionId} for config op: ${detail}`,
      );
    }
    return this.sessions[sessionId];
  }

  private async getOrCreateSession(params: {
    sessionId: string;
    cwd: string;
    mcpServers?: NewSessionRequest["mcpServers"];
    additionalDirectories?: NewSessionRequest["additionalDirectories"];
    _meta?: NewSessionRequest["_meta"];
  }): Promise<NewSessionResponse> {
    const existingSession = this.sessions[params.sessionId];
    if (existingSession) {
      const fingerprint = computeSessionFingerprint(params);
      if (fingerprint === existingSession.sessionFingerprint) {
        // ⚠️ Short-circuit: the ALREADY-RUNNING query is returned untouched, so
        // a `_meta.claudeCode.outputStyle` differing from the one this session
        // was created with is NOT picked up here (brick 4d16ab8b A6c). That is
        // correct for the shipped design and must not be "optimised": a style
        // change binds by acpx persisting the option and TERMINATING the queue
        // owner, which kills this adapter process too — the next prompt cold-
        // spawns a fresh adapter, `this.sessions` is empty, and `createSession`
        // composes the new style into a fresh query's system prompt. Making
        // this path re-apply a changed style INSIDE a live process is the
        // forbidden half-applied state (see `applyConfigOptionValue`), and
        // adding the style to `computeSessionFingerprint` to force a teardown
        // would recreate the SDK query on every reconnect whose caller happens
        // to omit the field.
        return {
          sessionId: params.sessionId,
          modes: existingSession.modes,
          models: existingSession.models,
          configOptions: existingSession.configOptions,
        };
      }

      // Session-defining params changed (e.g. cwd pointed at a git worktree,
      // or MCP servers reconfigured). Tear down the existing session and
      // recreate it so the underlying Query process picks up the new values.
      await this.teardownSession(params.sessionId);
    }

    const response = await this.createSession(
      {
        cwd: params.cwd,
        mcpServers: params.mcpServers ?? [],
        additionalDirectories: params.additionalDirectories,
        _meta: params._meta,
      },
      {
        resume: params.sessionId,
      },
    );

    return {
      sessionId: response.sessionId,
      modes: response.modes,
      models: response.models,
      configOptions: response.configOptions,
    };
  }

  /**
   * Await an init/resume promise (`q.initializationResult()`) but BOUNDED
   * (CONCEPTION §3, D2):
   *   • emit a `_claude/sessionStatus` heartbeat every RESUME_HEARTBEAT_MS so a
   *     long resume never looks dead and the client stream keeps advancing
   *     (defeating staleness) — without changing the `session/update` stream-tail
   *     kind the server uses to tell `resuming` from `working`; and
   *   • HARD-FAIL at INIT_HARD_MS with a STRUCTURED terminal error instead of
   *     hanging forever, aborting + closing the orphaned query so its child
   *     process doesn't leak (the session isn't registered yet, so
   *     teardownSession can't reach it).
   * This SURFACES + bounds the hang; it is not the cure — a natively-blocked
   * child is only cured by an external process force-restart.
   */
  private async awaitInitializationBounded<T>(
    initPromise: Promise<T>,
    opts: { sessionId: string; isResume: boolean; abort: () => void; close: () => void },
  ): Promise<T> {
    const { sessionId, isResume } = opts;
    const startedAt = Date.now();
    const heartbeat = setInterval(() => {
      const elapsedMs = Date.now() - startedAt;
      const seconds = Math.round(elapsedMs / 1000);
      void this.client
        .extNotification(SESSION_STATUS_NOTIFICATION, {
          sessionId,
          phase: isResume ? "resuming" : "initializing",
          elapsedMs,
          hardLimitMs: INIT_HARD_MS,
          message: `${isResume ? "still resuming" : "still initializing"} — ${seconds}s`,
        })
        .catch(() => {});
    }, RESUME_HEARTBEAT_MS);
    let hardTimer: ReturnType<typeof setTimeout> | undefined;
    let timedOut = false;
    try {
      return await Promise.race([
        initPromise,
        new Promise<never>((_, reject) => {
          hardTimer = setTimeout(() => {
            timedOut = true;
            reject(
              RequestError.internalError(
                {
                  "_claude/timeout": "init",
                  phase: isResume ? "resume" : "init",
                  elapsedMs: INIT_HARD_MS,
                },
                isResume
                  ? "Resume timed out — the session may be too large to rehydrate. " +
                      "Try Hard recover or start a fresh session."
                  : "Initialization timed out. Try Hard recover or start a fresh session.",
              ),
            );
          }, INIT_HARD_MS);
        }),
      ]);
    } catch (error) {
      if (timedOut) {
        try {
          opts.abort();
        } catch {
          /* best-effort */
        }
        try {
          opts.close();
        } catch {
          /* best-effort */
        }
      }
      throw error;
    } finally {
      clearInterval(heartbeat);
      if (hardTimer) clearTimeout(hardTimer);
    }
  }

  private async createSession(
    params: NewSessionRequest,
    creationOpts: { resume?: string; forkSession?: boolean } = {},
  ): Promise<NewSessionResponse> {
    // We want to create a new session id unless it is resume,
    // but not resume + forkSession.
    let sessionId;
    if (creationOpts.forkSession) {
      sessionId = randomUUID();
    } else if (creationOpts.resume) {
      sessionId = creationOpts.resume;
    } else {
      sessionId = randomUUID();
    }

    const input = new Pushable<SDKUserMessage>();

    const settingsManager = new SettingsManager(params.cwd, {
      logger: this.logger,
    });
    await settingsManager.initialize();

    const mcpServers: Record<string, McpServerConfig> = {};
    if (Array.isArray(params.mcpServers)) {
      for (const server of params.mcpServers) {
        if ("type" in server && (server.type === "http" || server.type === "sse")) {
          // HTTP or SSE type MCP server
          mcpServers[server.name] = {
            type: server.type,
            url: server.url,
            headers: server.headers
              ? Object.fromEntries(server.headers.map((e) => [e.name, e.value]))
              : undefined,
          };
        } else if (!("type" in server)) {
          // Stdio type MCP server (with or without explicit type field)
          mcpServers[server.name] = {
            type: "stdio",
            command: server.command,
            args: server.args,
            env: server.env
              ? Object.fromEntries(server.env.map((e) => [e.name, e.value]))
              : undefined,
          };
        }
      }
    }

    let systemPrompt: Options["systemPrompt"] = { type: "preset", preset: "claude_code" };
    if (params._meta?.systemPrompt) {
      const customPrompt = params._meta.systemPrompt;
      if (typeof customPrompt === "string") {
        systemPrompt = customPrompt;
      } else if (
        typeof customPrompt === "object" &&
        customPrompt !== null &&
        !Array.isArray(customPrompt)
      ) {
        // Forward all preset options (append, excludeDynamicSections, and
        // anything the SDK adds later) while locking type/preset.
        systemPrompt = {
          ...(customPrompt as object),
          type: "preset",
          preset: "claude_code",
        } as Options["systemPrompt"];
      }
    }

    const permissionMode = resolvePermissionMode(
      settingsManager.getSettings().permissions?.defaultMode,
      this.logger,
    );

    // Extract options from _meta if provided
    const sessionMeta = params._meta as NewSessionMeta | undefined;
    const userProvidedOptions = sessionMeta?.claudeCode?.options;

    // Fix A (resume): an authoritative context window learned by a prior run
    // of this session, round-tripped back in by acpx so a restored session
    // reports the correct window from its first mid-stream update instead of
    // re-guessing. Guard to a positive finite number; a bad/zero hint is
    // ignored and we fall back to the heuristic.
    const contextWindowHint = sessionMeta?.claudeCode?.contextWindowSizeHint;
    const restoredContextWindowHint =
      typeof contextWindowHint === "number" &&
      Number.isFinite(contextWindowHint) &&
      contextWindowHint > 0
        ? contextWindowHint
        : null;
    // The model the hint was learned for (fix A, model-aware): a resume may
    // advertise a different model first and then replay the pinned one; tagging
    // the restored window lets the model-switch branch re-apply it instead of
    // clobbering it with the plain-alias heuristic.
    const contextWindowHintModel = sessionMeta?.claudeCode?.contextWindowSizeHintModel;
    const restoredContextWindow =
      restoredContextWindowHint !== null &&
      typeof contextWindowHintModel === "string" &&
      contextWindowHintModel.length > 0
        ? { size: restoredContextWindowHint, modelId: contextWindowHintModel }
        : null;

    // Configure thinking tokens from environment variable
    const maxThinkingTokens = process.env.MAX_THINKING_TOKENS
      ? parseInt(process.env.MAX_THINKING_TOKENS, 10)
      : undefined;

    // Parse model configuration from environment (e.g. Bedrock model overrides)
    const modelConfig = parseModelConfig(process.env.CLAUDE_MODEL_CONFIG);

    // Resolve a concrete, non-"default" effort pin known at creation. Injecting
    // it as a FLAG-tier `env` block (via the creation `settings` option below)
    // makes the pin win from TURN 1 — otherwise the box's user-tier
    // `CLAUDE_CODE_EFFORT_LEVEL` env would beat it on the first turn (the
    // runtime `applyEffortToSdk` only lands from the turn it is applied). See
    // `applyEffortToSdk` / brick 5f35da58. Pin-gated: unset when unpinned.
    // `effortLevel` from resolved settings is the SDK union or undefined (never
    // "default"/"max"), so any string here is a concrete pin.
    const pinnedEffort = settingsManager.getSettings().effortLevel;
    const effortEnv = pinnedEffort ? { CLAUDE_CODE_EFFORT_LEVEL: pinnedEffort } : undefined;
    // Output style (brick 4d16ab8b). Trim only — NEVER case-fold: `default` is
    // lowercase while the other built-ins are capitalised, and custom styles are
    // named by their `name:` frontmatter, spaces included.
    //
    // ⚠️ THIS IS THE ONLY PLACE THE STYLE REACHES CLAUDE CODE, and it is the
    // seam the live control rests on. `createSession` is shared by newSession,
    // fork, resumeSession and loadSession, so folding the style in here covers
    // create AND resume in one site: a resume carrying a CHANGED style rebuilds
    // the system prompt with it while preserving the conversation (measured,
    // brick 4b2844f6 runs F1/F2, `session_id` unchanged, negative control
    // green). Do not add a second apply path — see `applyConfigOptionValue`.
    const rawOutputStyle = sessionMeta?.claudeCode?.outputStyle;
    const requestedOutputStyle =
      typeof rawOutputStyle === "string" && rawOutputStyle.trim().length > 0
        ? rawOutputStyle.trim()
        : undefined;
    // Merge the modelConfig-derived settings and the effort-pin `env` into a
    // single flag-tier `settings` object so the two don't clobber each other
    // (both live under the one `settings` key). Applied only when the caller
    // didn't supply its own `settings` via _meta — the caller keeps full
    // control, matching the modelConfig precedence rule.
    const creationSettings: Settings = {};
    if (modelConfig?.modelOverrides) creationSettings.modelOverrides = modelConfig.modelOverrides;
    if (modelConfig?.availableModels)
      creationSettings.availableModels = modelConfig.availableModels;
    if (effortEnv) creationSettings.env = effortEnv;
    // Same object, one more key — NOT a second `settings` key (there is only one
    // flag-tier slot, and a second would clobber the effort pin).
    if (requestedOutputStyle) creationSettings.outputStyle = requestedOutputStyle;

    // Disable this for now, not a great way to expose this over ACP at the moment (in progress work so we can revisit)
    const disallowedTools = ["AskUserQuestion"];

    // Naming Grep or Glob in `--allowedTools` is the only switch that stops the
    // Claude Code binary's "embedded search tools" mode, which drops the Grep/
    // Glob tools and shadows `grep`/`find` in the Bash tool with ugrep/bfs shell
    // functions. That ugrep runs with `-I`, so a file containing a NUL byte
    // yields no output and exit 1 — indistinguishable from "no match". A
    // settings.json `permissions.allow` entry does NOT count. Verified only on
    // the binary bundled with claude-agent-sdk 0.3.287 (Claude Code 2.1.287):
    // after any SDK/binary bump, re-check that `type grep` in a session still
    // prints /usr/bin/grep. (brick 1e2d905a)
    const allowedTools = [
      ...new Set([...(userProvidedOptions?.allowedTools || []), "Grep", "Glob"]),
    ];

    // Resolve which built-in tools to expose.
    // Explicit tools array from _meta.claudeCode.options takes precedence.
    // disableBuiltInTools is a legacy shorthand for tools: [] — kept for
    // backward compatibility but callers should prefer the tools array.
    const tools: Options["tools"] =
      userProvidedOptions?.tools ??
      (params._meta?.disableBuiltInTools === true ? [] : { type: "preset", preset: "claude_code" });

    const abortController = userProvidedOptions?.abortController || new AbortController();

    // Per-session task state. Created here (rather than in the session record
    // below) so the TaskCreated/TaskCompleted hook callbacks can close over
    // the same Map that the streaming message handler will read from.
    const taskState: TaskState = new Map();

    const options: Options = {
      systemPrompt,
      settingSources: ["user", "project", "local"],
      ...(maxThinkingTokens !== undefined && { maxThinkingTokens }),
      ...userProvidedOptions,
      // A project/local settings file can run more than hooks: auth helpers and
      // subprocess env are executable too. Keep their instruction files as text.
      ...(isControlPod()
        ? {
            settingSources: ["user"] as Options["settingSources"],
            systemPrompt: await appendControlProjectMemory(
              params.cwd,
              userProvidedOptions?.systemPrompt ?? systemPrompt,
            ),
          }
        : {}),
      // CLAUDE_MODEL_CONFIG env var is a fallback for model configuration
      // (e.g. Bedrock model ID overrides), and the effort-pin `env` block makes
      // a pinned reasoning effort win from turn 1 (see `creationSettings`).
      // When the caller provides settings via _meta, we intentionally ignore
      // both — the caller is assumed to have full control over configuration.
      // ⚠️ This guard now gates THREE things, the output style included
      // (brick 4d16ab8b A3): a caller supplying its own `settings` opts out of
      // the model-config fallback, the effort pin AND `_meta.claudeCode.
      // outputStyle`. That is the documented all-or-nothing contract, and it is
      // exactly why the style travels as its own `_meta` field rather than
      // through `options.settings`.
      ...(!userProvidedOptions?.settings &&
        Object.keys(creationSettings).length > 0 && { settings: creationSettings }),
      env: {
        // Default only — process.env and the caller's env still win. Without it
        // the restored Grep tool runs Claude's embedded rg, which is hard-wired
        // `--no-config` and so never reads the image's ripgreprc: NUL-bearing
        // files drop out silently again. The image sets this var on
        // PID 1 only, and an owner spawned from an ssh shell never inherits it.
        // Safe where no system rg exists: in the bundled binary (SDK 0.3.287)
        // `qJ()` takes the system branch only if `gs(USE_BUILTIN_RIPGREP)` AND
        // `Tm("rg")` resolves on PATH; otherwise it falls through to embedded
        // rg, i.e. today's behaviour. (brick 1e2d905a, finding F1)
        USE_BUILTIN_RIPGREP: "0",
        // Default only (brick 063fa47d, Daniel 2026-12-04: "we need to enforce the maximum";
        // when to hand over is atrium's decision). Without it Claude Code compacts a 1M model
        // at a server-flag-lowered 400k window; with it at the model's full window (the
        // value is above every window; the engine clamps it to the model's own). process.env and the caller's env
        // still win, so a test session can lower the window on purpose.
        CLAUDE_CODE_AUTO_COMPACT_WINDOW: String(ENFORCED_AUTO_COMPACT_WINDOW),
        // Default only (brick 0dacf194). acpx's subscription switch / auto-failover resumes a
        // session under ANOTHER account's CLAUDE_CONFIG_DIR. Claude Code 2.1.341 "stops
        // `claude -p` before continuing another account's session (rolling out)"; this var
        // is its documented opt-out. On devbox 2026-12-10 the stop did not reproduce on
        // 2.1.341 in either print or stream-json mode (flag apparently not yet on), so this
        // guards the rollout, not an observed failure. process.env and the caller's env win.
        CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG: "1",
        ...process.env,
        ...userProvidedOptions?.env,
        ...createEnvForGateway(this.gatewayAuthRequest),
        // Opt-in to session state events like when the agent is idle
        CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS: "1",
      },
      // Override certain fields that must be controlled by ACP
      cwd: params.cwd,
      includePartialMessages: true,
      mcpServers: { ...(userProvidedOptions?.mcpServers || {}), ...mcpServers },
      // If we want bypassPermissions to be an option, we have to allow it here.
      // But it doesn't work in root mode, so we only activate it if it will work.
      allowDangerouslySkipPermissions: ALLOW_BYPASS,
      permissionMode,
      canUseTool: this.canUseTool(sessionId),
      pathToClaudeCodeExecutable: process.env.CLAUDE_CODE_EXECUTABLE ?? (await claudeCliPath()),
      extraArgs: {
        ...userProvidedOptions?.extraArgs,
        "replay-user-messages": "",
      },
      allowedTools,
      disallowedTools: [...(userProvidedOptions?.disallowedTools || []), ...disallowedTools],
      tools,
      hooks: {
        ...userProvidedOptions?.hooks,
        PostToolUse: [
          ...(userProvidedOptions?.hooks?.PostToolUse || []),
          {
            hooks: [
              createPostToolUseHook(this.logger, {
                onEnterPlanMode: async () => {
                  await this.client.sessionUpdate({
                    sessionId,
                    update: {
                      sessionUpdate: "current_mode_update",
                      currentModeId: "plan",
                    },
                  });
                  await this.updateConfigOption(sessionId, "mode", "plan");
                },
              }),
            ],
          },
        ],
        TaskCreated: [
          ...(userProvidedOptions?.hooks?.TaskCreated || []),
          {
            hooks: [
              createTaskHook({
                taskState,
                onChange: async () => {
                  await this.client.sessionUpdate({
                    sessionId,
                    update: {
                      sessionUpdate: "plan",
                      entries: taskStateToPlanEntries(taskState),
                    },
                  });
                },
              }),
            ],
          },
        ],
        TaskCompleted: [
          ...(userProvidedOptions?.hooks?.TaskCompleted || []),
          {
            hooks: [
              createTaskHook({
                taskState,
                onChange: async () => {
                  await this.client.sessionUpdate({
                    sessionId,
                    update: {
                      sessionUpdate: "plan",
                      entries: taskStateToPlanEntries(taskState),
                    },
                  });
                },
              }),
            ],
          },
        ],
      },
      ...creationOpts,
      abortController,
    };

    // Prefer the official ACP `additionalDirectories` field. Fall back to the
    // legacy `_meta.additionalRoots` extension for clients that haven't been
    // updated yet. Either source is merged with directories supplied via
    // `_meta.claudeCode.options.additionalDirectories` (SDK pass-through).
    const acpAdditionalDirectories =
      params.additionalDirectories ?? sessionMeta?.additionalRoots ?? [];
    options.additionalDirectories = [
      ...(userProvidedOptions?.additionalDirectories ?? []),
      ...acpAdditionalDirectories,
    ];

    if (creationOpts?.resume === undefined || creationOpts?.forkSession) {
      // Set our own session id if not resuming an existing session.
      options.sessionId = sessionId;
    }

    // Handle abort controller from meta options
    if (abortController?.signal.aborted) {
      throw new Error("Cancelled");
    }

    const q = query({
      prompt: input,
      options,
    });

    // INIT/RESUME bounded timeout + heartbeat (CONCEPTION §3, D2). Never block
    // forever on a heavy resume or a blocked child: emit "still resuming — N s"
    // heartbeats and HARD-FAIL at INIT_HARD_MS with a structured terminal error.
    let initializationResult;
    try {
      initializationResult = await this.awaitInitializationBounded(q.initializationResult(), {
        sessionId,
        isResume: Boolean(creationOpts.resume),
        abort: () => abortController.abort(),
        close: () => q.close(),
      });
    } catch (error) {
      if (
        creationOpts.resume &&
        error instanceof Error &&
        (error.message === "Query closed before response received" ||
          error.message.includes("No conversation found with session ID"))
      ) {
        throw RequestError.resourceNotFound(sessionId);
      }
      throw error;
    }

    if (
      shouldHideClaudeAuth() &&
      initializationResult.account.subscriptionType &&
      !this.gatewayAuthRequest
    ) {
      throw RequestError.authRequired(
        undefined,
        "This integration does not support using claude.ai subscriptions.",
      );
    }

    // Apply user's `availableModels` allowlist from settings.json before any
    // downstream model handling. The SDK only enforces this allowlist in its
    // own UI, not in `initializationResult.models`, so we filter here to keep
    // configOptions, the current-model resolver, and the stored modelInfos
    // consistent with what the user configured.
    const settingsAvailableModels = settingsManager.getSettings().availableModels;
    const allowedModels = Array.isArray(settingsAvailableModels)
      ? applyAvailableModelsAllowlist(initializationResult.models, settingsAvailableModels)
      : initializationResult.models;

    // `getAvailableModels` may re-label the user's pinned model so its
    // advertised id stays stable across new/resume (see its docs). Use the
    // returned `resolvedModelInfos` — not the pre-call `allowedModels` — for
    // every downstream model lookup so the stored `modelInfos`, advertised
    // ids, and `currentModelId` remain mutually consistent.
    const availableModels = await getAvailableModels(
      q,
      allowedModels,
      initializationResult.models,
      settingsManager,
      this.logger,
    );

    // Advertise the Claude "fable" model. The bundled Claude Code binary knows
    // and can RUN fable for our Claude Max accounts, but a server-side launch
    // gate hides it from the advertised model menu — so `initializationResult.
    // models` never contains it, even on the latest SDK. Inject it here, after
    // the SDK/allowlist list is resolved, so a generic ACP client (acpx) can
    // pin `--model fable` and pass the client-side support gate. The injection
    // runs on EVERY init — new AND resume — via the shared `createSession`
    // path, which is exactly what keeps the advertised id the literal `fable`
    // on resume (the SDK would otherwise surface the resolved concrete id
    // `claude-fable-5`, drifting the advertised value and breaking the acpx
    // replay gate — the failure mode `opus[1m]` hit). See `injectFableModel`.
    const __fableInjected = injectFableModel(availableModels.state, availableModels.modelInfos);
    const { state: models, modelInfos: resolvedModelInfos } = injectOpusModel(
      __fableInjected.state,
      __fableInjected.modelInfos,
    );

    // Gate `auto` (and future model-specific modes) on the resolved model's
    // `ModelInfo`. See `buildAvailableModes` for the canonical SDK signal.
    const currentModelInfo = resolvedModelInfos.find((m) => m.value === models.currentModelId);
    const availableModes = buildAvailableModes(currentModelInfo);

    // Clamp `permissionMode` if the resolved session does not offer it. The
    // common case is `permissions.defaultMode: "auto"` resolving to a model
    // that does not support auto mode (e.g. Haiku); without this clamp the
    // SDK would later throw `"auto mode unavailable for this model"` from
    // `setPermissionMode`. Keep `permissionMode` as the resolved user intent
    // (matches what was passed into `options.permissionMode` above) and use
    // `effectiveMode` for the post-clamp value the session actually runs in.
    let effectiveMode: PermissionMode = permissionMode;
    if (!availableModes.some((m) => m.id === effectiveMode)) {
      if (effectiveMode === "auto") {
        this.logger.error(
          `permissions.defaultMode "auto" is not available for model ` +
            `"${models.currentModelId}"; falling back to "default".`,
        );
      } else {
        this.logger.error(
          `permissions.defaultMode "${effectiveMode}" is not available in ` +
            `this session; falling back to "default".`,
        );
      }
      effectiveMode = "default";
      // Sync the SDK so it doesn't keep "auto" cached internally. Wrapped in
      // try/catch since failing here would abort session creation entirely.
      try {
        await q.setPermissionMode("default");
      } catch (err) {
        this.logger.error("Failed to sync clamped permissionMode to SDK:", err);
      }
    }

    const modes = {
      currentModeId: effectiveMode,
      availableModes,
    };

    // Output style, straight from the harness's own init handshake (A4). Both
    // fields are optional here on purpose: an older CLI — or any harness that
    // does not know the concept — simply omits them, and an empty
    // `availableOutputStyles` makes `buildConfigOptions` advertise NO option at
    // all, which is the honest "this session does not support styles" signal
    // acpx and acpx-ui derive support from (never an agent-name allowlist).
    const availableOutputStyles = Array.isArray(initializationResult.available_output_styles)
      ? initializationResult.available_output_styles
      : [];
    const reportedOutputStyle =
      typeof initializationResult.output_style === "string"
        ? initializationResult.output_style
        : undefined;
    // ⚠️ Claude Code does NOT validate `outputStyle`: a bogus name is accepted
    // and echoed straight back as the session's active style (measured, PROBES
    // P3). So a mismatch here means a style we were asked for did not exist —
    // the session is silently running the default while every surface would
    // otherwise claim the requested style is set. Say so loudly; the clamp in
    // `buildConfigOptions` keeps the ADVERTISED value honest.
    if (
      requestedOutputStyle &&
      availableOutputStyles.length > 0 &&
      !availableOutputStyles.includes(requestedOutputStyle)
    ) {
      this.logger.error(
        `Session ${sessionId}: requested output style "${requestedOutputStyle}" is not one of ` +
          `[${availableOutputStyles.join(", ")}]. Claude Code accepts unknown style names without ` +
          `error, so this session is running the default prompt. Not advertising it as active.`,
      );
    }

    const configOptions = buildConfigOptions(
      modes,
      models,
      resolvedModelInfos,
      settingsManager.getSettings().effortLevel,
      { current: reportedOutputStyle, available: availableOutputStyles },
    );

    // Apply the initial effort level to the SDK so it matches the UI default.
    // Pin-gated: only when a concrete, non-"default" effort is resolved at
    // creation — unpinned sessions are left untouched so the box default
    // governs. The creation `settings.env` below is the belt-and-suspenders
    // for turn 1; this runtime apply covers the flag layer authoritatively.
    const initialEffort = configOptions.find((o) => o.id === "effort");
    if (
      initialEffort &&
      typeof initialEffort.currentValue === "string" &&
      initialEffort.currentValue !== "default"
    ) {
      await applyEffortToSdk(q, initialEffort.currentValue);
    }

    // ⚠️ THE OUTPUT STYLE HAS NO COUNTERPART HERE, AND MUST NOT GROW ONE
    // (brick 4d16ab8b A6/A8). This is the single highest-risk line in the
    // feature — not because it is subtle, but because DESIGN row A8 ORIGINALLY
    // TOLD YOU TO WRITE IT ("apply the initial style the same way the initial
    // effort is applied", and the effort code right above is literally an
    // `applyFlagSettings` call). That row has since been corrected, but a line
    // the spec had to publicly take back is exactly the line a future reader
    // will try to "restore". It is pinned by
    // `R-6 #1 at the createSession/A8 site` in src/tests/output-style.test.ts;
    // adding the call here turns those cases red.
    //
    // Effort needs this runtime apply because its
    // authority is an env var the harness re-applies every turn. The style does
    // not: it was folded into the flag-tier creation `settings` above, so the
    // fresh query composed its system prompt WITH the style and it is in force
    // from turn 1 — nothing is left to apply. Adding
    // `await q.applyFlagSettings({ outputStyle: ... })` here would move the
    // style into the LIVE flag slot, which is a DIFFERENT slot from the
    // create-time one (measured, brick 4b2844f6 runs D/E) — and the live slot
    // is the one that moves the config and the per-turn reminder while leaving
    // the system prompt frozen. See `applyConfigOptionValue`.

    this.sessions[sessionId] = {
      query: q,
      input: input,
      cancelled: false,
      cwd: params.cwd,
      sessionFingerprint: computeSessionFingerprint(params),
      settingsManager,
      accumulatedUsage: {
        inputTokens: 0,
        outputTokens: 0,
        cachedReadTokens: 0,
        cachedWriteTokens: 0,
      },
      modes,
      models,
      modelInfos: resolvedModelInfos,
      configOptions,
      availableOutputStyles,
      promptRunning: false,
      pendingMessages: new Map(),
      nextPendingOrder: 0,
      abortController,
      emitRawSDKMessages: sessionMeta?.claudeCode?.emitRawSDKMessages ?? false,
      activePromptResolve: null,
      pendingSdkMessages: [],
      backgroundLoopError: null,
      // Precedence: an authoritative window restored from a prior run of this
      // session (fix A — acpx round-trips the last learned window on resume) >
      // the positive heuristic (`[1m]`/`default`/`fable`) > DEFAULT. This is
      // what makes a resumed 1M session report 1M from its first post-resume
      // usage_update instead of re-guessing 200k.
      contextWindowSize:
        restoredContextWindowHint ??
        inferContextWindowFromModel(models.currentModelId, currentModelInfo?.description) ??
        DEFAULT_CONTEXT_WINDOW,
      restoredContextWindow,
      taskState,
    };

    this.startBackgroundReaderLoop(sessionId);

    return {
      sessionId,
      models,
      modes,
      configOptions,
    };
  }

  /**
   * brick 21b73df0 — a person's Stop must stop a prompt that was parked (steered) behind the stopped turn.
   *
   * `prompt()` pushes a concurrent prompt's message into the SDK input at once and parks; `cancel()` answers it
   * `cancelled` and interrupts the running turn. The message stays queued inside Claude Code, which then runs it as a
   * turn of its own: measured on the real adapter, the steered tool call ran and its file was written ~2-6 s after
   * the client had settled the turn idle (brick 21b73df0 DIAGNOSIS.md). Such a turn opens with the replay of the
   * withdrawn uuid. From there to its `session_state_changed: idle` this drops every message (none reaches the
   * client or a prompt loop — a loop that took this idle would end ITS turn early) and interrupts the turn.
   *
   * ⚠️ Do NOT end the discard on the turn's `result`, nor on any user message: tool results are user messages, and
   * the idle follows the result. The discard ends early only on the replay of ANOTHER prompt (`isReplay`), which
   * means the SDK has moved on to a new turn without an idle. src/tests/cancel-withdraws-parked.test.ts covers both.
   * Returns true when the message was dropped.
   */
  private discardWithdrawnTurnMessage(
    sessionId: string,
    session: Session,
    message: SDKMessage,
  ): boolean {
    const replayUuid =
      message.type === "user" && "uuid" in message && typeof message.uuid === "string"
        ? message.uuid
        : undefined;
    if (replayUuid !== undefined && session.withdrawnPromptUuids?.delete(replayUuid)) {
      session.discardingWithdrawnTurn = true;
      void session.query.interrupt().catch((err) => {
        this.logger.error(
          `Session ${sessionId}: failed to interrupt a withdrawn prompt's turn:`,
          err,
        );
      });
      return true;
    }
    if (!session.discardingWithdrawnTurn) {
      return false;
    }
    if (replayUuid !== undefined && "isReplay" in message && message.isReplay === true) {
      session.discardingWithdrawnTurn = false;
      return false;
    }
    if (
      message.type === "system" &&
      message.subtype === "session_state_changed" &&
      message.state === "idle"
    ) {
      session.discardingWithdrawnTurn = false;
    }
    return true;
  }

  /**
   * Persistent background reader loop: the sole consumer of session.query.
   * Routes each message to the active prompt handler (if one is running) or
   * processes it as an idle inter-turn update (subagent activity after end_turn).
   */
  private startBackgroundReaderLoop(sessionId: string): void {
    const loop = async () => {
      const session = this.sessions[sessionId];
      if (!session) return;

      try {
        while (true) {
          const { value, done } = await session.query.next();

          if (value?.type === "system" && value.subtype === "init") {
            const capabilities = (value as { capabilities?: unknown }).capabilities;
            session.cliCapabilities = Array.isArray(capabilities)
              ? capabilities.filter((c): c is string => typeof c === "string")
              : [];
            // brick 21b73df0 — one line per init, so a rig can PROVE which Stop path a session has.
            const version = (value as { claude_code_version?: unknown }).claude_code_version;
            this.logger.log(
              `[claude-agent-acp] session ${sessionId}: Claude Code ${typeof version === "string" ? version : "unknown"}, ` +
                `${CANCEL_QUEUED_CAPABILITY} ${session.cliCapabilities.includes(CANCEL_QUEUED_CAPABILITY) ? "present" : "absent"}`,
            );
          }
          // Contract 2: track the SDK state for EVERY message before any routing or discard, so the
          // idle-time branch below sends `_claude/sessionState` exactly on a change.
          let sdkStateChanged = false;
          if (value?.type === "system" && value.subtype === "session_state_changed") {
            sdkStateChanged = value.state !== session.sdkState;
            session.sdkState = value.state;
          }
          // Monitor's tool result names its task and its deadline (MonitorOutput.taskId/timeoutMs/
          // persistent); read here, where both routes (prompt and idle) pass.
          if (value?.type === "user") {
            void this.noteMonitorResult(sessionId, value);
          }
          if (value && this.discardWithdrawnTurnMessage(sessionId, session, value)) {
            continue;
          }

          if (done || !value) {
            // Session ended — wake any waiting prompt so it can return/throw.
            if (session.activePromptResolve) {
              const resolve = session.activePromptResolve;
              session.activePromptResolve = null;
              resolve(null);
            } else if (session.promptRunning) {
              // Loop owns the stream but is mid-await: queue a null sentinel so
              // its next park observes stream end (A1).
              session.pendingSdkMessages.push(null);
            }
            break;
          }

          // `sdk_idle` lifecycle signal (brick a147982f, A4): sent BEFORE the
          // routing below, so a routing hole that strands the prompt loop still
          // leaves the client an attributed signal to arm its watchdog on.
          // Fire-and-forget: the write is enqueued synchronously, so it reaches
          // the client ahead of the loop's `completing` and the response, and
          // the routing below stays untouched. The condition mirrors the loop's
          // own: the routing below hands every message to the owning loop while
          // `promptRunning`, and that loop takes the first idle it is given as
          // its turn's end. `activePromptId` is unset during idle-time turns
          // (S3), for prompts that carried no id, and once the loop has exited.
          if (
            value.type === "system" &&
            value.subtype === "session_state_changed" &&
            value.state === "idle" &&
            session.promptRunning &&
            session.activePromptId
          ) {
            void this.client
              .extNotification(PROMPT_LIFECYCLE_NOTIFICATION, {
                sessionId,
                promptId: session.activePromptId,
                phase: "sdk_idle",
              })
              .catch((err) =>
                this.logger.error(
                  `Session ${sessionId}: failed to send prompt lifecycle "sdk_idle":`,
                  err,
                ),
              );
          }

          if (session.activePromptResolve) {
            // Deliver to the active prompt's nextMessage() call.
            const resolve = session.activePromptResolve;
            session.activePromptResolve = null;
            resolve(value);
          } else if (session.promptRunning) {
            // A1: a prompt owns the stream but its loop is mid-await (no resolver
            // parked). Buffer instead of routing to handleIdleMessage — which
            // silently discarded turn-control messages and withheld the response
            // (RCA §1.2). nextMessage() drains this at the next park. Buffer ALL
            // message types: classification is where bugs live, and a buffered
            // content chunk is simply processed milliseconds later, exactly as a
            // parked-path delivery would be.
            if (!session.backgroundLoopError) {
              if (session.pendingSdkMessages.length >= MAX_PENDING_SDK_MESSAGES) {
                // Overflow ⇒ the loop is wedged and the buffer is masking it.
                // Loud failure: stage the error and queue a null sentinel so the
                // loop terminates the turn through the existing error path.
                session.backgroundLoopError = new Error(
                  `Session ${sessionId}: buffered SDK message count exceeded ` +
                    `${MAX_PENDING_SDK_MESSAGES}; terminating the turn instead of ` +
                    `dropping messages.`,
                );
                session.pendingSdkMessages.push(null);
              } else {
                session.pendingSdkMessages.push(value);
              }
            }
          } else {
            // Genuine inter-turn (idle) message: emit raw if configured, then forward.
            // ⚠️ Only HERE, never in the prompt loop nor in its post-turn drain: a prompt's turns are
            // framed by acpx; this signal frames the turns nobody prompted (Contract 2).
            if (
              sdkStateChanged &&
              value.type === "system" &&
              value.subtype === "session_state_changed"
            ) {
              await this.sendSessionState(sessionId, value.state);
            }
            if (
              session.emitRawSDKMessages &&
              shouldEmitRawMessage(session.emitRawSDKMessages, value)
            ) {
              await this.client.extNotification("_claude/sdkMessage", {
                sessionId,
                message: value as Record<string, unknown>,
              });
            }
            await this.handleIdleMessage(value, sessionId);
          }
        }
      } catch (error) {
        // Claude process died — store error so the prompt can re-throw it.
        session.backgroundLoopError = error instanceof Error ? error : new Error(String(error));
        if (session.activePromptResolve) {
          const resolve = session.activePromptResolve;
          session.activePromptResolve = null;
          resolve(null);
        } else if (session.promptRunning) {
          // Loop is mid-await: queue a null sentinel so its next park returns
          // null and re-throws backgroundLoopError (A1).
          session.pendingSdkMessages.push(null);
        }
      }
    };

    loop(); // fire and forget; errors are handled internally
  }

  /**
   * Handle a message that arrives while no prompt is active (idle inter-turn).
   * Forwards stream_event, assistant, and result messages as session/update
   * notifications so ACPX can observe teammate-triggered main-agent activity.
   */
  private async handleIdleMessage(message: SDKMessage, sessionId: string): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return;

    switch (message.type) {
      case "stream_event": {
        for (const notification of streamEventToAcpNotifications(
          message,
          sessionId,
          this.toolUseCache,
          this.client,
          this.logger,
          {
            clientCapabilities: this.clientCapabilities,
            cwd: session.cwd,
            taskState: session.taskState,
            subagentCache: this.subagentCache,
          },
        )) {
          await this.client.sessionUpdate(notification);
        }
        break;
      }
      case "assistant": {
        const content = message.message.content.filter(
          (item: any) => !["text", "thinking"].includes(item.type),
        );
        for (const notification of toAcpNotifications(
          content,
          message.message.role,
          sessionId,
          this.toolUseCache,
          this.client,
          this.logger,
          {
            clientCapabilities: this.clientCapabilities,
            parentToolUseId: message.parent_tool_use_id,
            cwd: session.cwd,
            taskState: session.taskState,
            subagentCache: this.subagentCache,
            claudeUuid: message.uuid,
          },
        )) {
          await this.client.sessionUpdate(notification);
        }

        // See the identical correction in the main prompt loop above: live
        // text/thinking content streams before the real transcript uuid is
        // known, so it's filtered out of the consolidated message here and
        // needs a trailing, content-free notification to carry the uuid.
        if (
          message.message.content.some(
            (item: any) => item.type === "text" || item.type === "thinking",
          )
        ) {
          for (const notification of toAcpNotifications(
            "",
            "assistant",
            sessionId,
            this.toolUseCache,
            this.client,
            this.logger,
            {
              clientCapabilities: this.clientCapabilities,
              parentToolUseId: message.parent_tool_use_id,
              cwd: session.cwd,
              taskState: session.taskState,
              subagentCache: this.subagentCache,
              claudeUuid: message.uuid,
            },
          )) {
            await this.client.sessionUpdate(notification);
          }
        }
        break;
      }
      case "result": {
        // Accumulate usage from idle teammate turns.
        session.accumulatedUsage.inputTokens += message.usage.input_tokens;
        session.accumulatedUsage.outputTokens += message.usage.output_tokens;
        session.accumulatedUsage.cachedReadTokens += message.usage.cache_read_input_tokens;
        session.accumulatedUsage.cachedWriteTokens += message.usage.cache_creation_input_tokens;
        break;
      }
      case "system": {
        if (message.subtype === "background_tasks_changed") {
          await this.onBackgroundTasksChanged(message.tasks, sessionId);
        } else if (message.subtype === "task_started") {
          await this.onBackgroundTaskStarted(message.task_id, message.tool_use_id, sessionId);
        }
        if (message.subtype === "task_started" && message.tool_use_id) {
          await this.onTeammateSpawned(
            message.tool_use_id,
            message.task_id,
            message.description,
            sessionId,
          );
        } else if (message.subtype === "task_progress") {
          await this.onTaskProgress(
            message.tool_use_id,
            message.task_id,
            message.last_tool_name,
            sessionId,
          );
        } else if (message.subtype === "task_notification") {
          await this.onTaskNotification(
            message.tool_use_id,
            message.task_id,
            message.status,
            sessionId,
          );
        }
        break;
      }
      default:
        break;
    }
  }

  /**
   * `background_tasks_changed` (in a prompt or idle): replace the session's live
   * set with the non-ambient tasks and forward it as
   * {@link BACKGROUND_TASKS_NOTIFICATION}. Ambient tasks are not activity by the
   * SDK's own definition, so a set that differs only in ambient tasks sends
   * nothing.
   */
  private async onBackgroundTasksChanged(
    tasks: Array<{
      task_id: string;
      task_type: string;
      description: string;
      ambient?: boolean;
      parent_task_id?: string;
    }>,
    sessionId: string,
  ): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return;
    const tracker = trackerOf(session);
    const now = new Date().toISOString();
    tracker.live = tasks
      .filter((t) => t.ambient !== true)
      .map((t) => ({
        taskId: t.task_id,
        taskType: t.task_type,
        description: t.description,
        ...(typeof t.parent_task_id === "string" &&
          t.parent_task_id.length > 0 && { parentTaskId: t.parent_task_id }),
      }));
    const liveIds = new Set(tracker.live.map((t) => t.taskId));
    for (const id of tracker.live.map((t) => t.taskId)) {
      if (!tracker.startedAt.has(id)) tracker.startedAt.set(id, now);
    }
    for (const map of [
      tracker.startedAt,
      tracker.toolNames,
      tracker.toolUseIds,
      tracker.monitorResults,
      tracker.output,
    ]) {
      for (const id of [...(map?.keys() ?? [])]) {
        if (!liveIds.has(id)) map?.delete(id);
      }
    }
    await this.sendBackgroundTasks(sessionId, tracker, now);
    this.syncBackgroundTimer(sessionId, session, tracker);
  }

  /**
   * `task_started`: remember which tool started the task, so the payload can
   * name it (Monitor vs a plain command) and read its launch input (the
   * timeouts). When the task is already in the live set (the SDK sent
   * `background_tasks_changed` first), the set is re-sent with the name.
   */
  private async onBackgroundTaskStarted(
    taskId: string,
    toolUseId: string | undefined,
    sessionId: string,
  ): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session || !toolUseId) return;
    const tracker = trackerOf(session);
    (tracker.toolUseIds ??= new Map()).set(taskId, toolUseId);
    const toolName = this.toolUseCache[toolUseId]?.name;
    if (!toolName) return;
    tracker.toolNames.set(taskId, toolName);
    if (tracker.live.some((t) => t.taskId === taskId)) {
      await this.sendBackgroundTasks(sessionId, tracker, new Date().toISOString());
    }
  }

  /**
   * A tool result shaped like Monitor's (`MonitorOutput`: `taskId` + `timeoutMs`, `persistent?`):
   * remember it by task id. It is used only for a task whose tool is Monitor (decided at send
   * time, so a result read before the prompt loop cached the tool_use is not lost). A live task's
   * set is re-sent with the deadline.
   */
  private async noteMonitorResult(sessionId: string, message: SDKMessage): Promise<void> {
    const result = (message as { tool_use_result?: unknown }).tool_use_result;
    if (!result || typeof result !== "object") return;
    const r = result as { taskId?: unknown; timeoutMs?: unknown; persistent?: unknown };
    if (typeof r.taskId !== "string" || typeof r.timeoutMs !== "number") return;
    const session = this.sessions[sessionId];
    if (!session) return;
    const tracker = trackerOf(session);
    (tracker.monitorResults ??= new Map()).set(r.taskId, {
      timeoutMs: r.timeoutMs,
      persistent: r.persistent === true,
    });
    if (tracker.live.some((t) => t.taskId === r.taskId)) {
      await this.sendBackgroundTasks(sessionId, tracker, new Date().toISOString());
    }
  }

  /**
   * Once per session/new, load, resume and fork, after the response: send the current set — empty
   * included, and even when it equals the last payload. A client learns that THIS adapter process
   * forwards the set only from a payload it has seen since the process started (acpx-ui decides it
   * per adapter process, at `initialize`); an announcement only on change left a respawned owner
   * (idle release, recover, pod restart) reading as non-forwarding until its next background change
   * — today's phantom "Running tool" at every turn start (test-engineer D4, brick cec4c064).
   */
  private async announceBackgroundTasks(sessionId: string): Promise<void> {
    const session = this.sessions[sessionId];
    if (!session) return;
    const tracker = trackerOf(session);
    tracker.lastSentKey = undefined;
    await this.sendBackgroundTasks(sessionId, tracker, new Date().toISOString());
    this.syncBackgroundTimer(sessionId, session, tracker);
  }

  /** The payload's tasks (Contract 1), before the whole-params cap. */
  private backgroundTaskPayloads(
    tracker: BackgroundTaskTracker,
    at: string,
  ): BackgroundTaskPayload[] {
    const startedOf = (id: string) => tracker.startedAt.get(id) ?? at;
    // `lastLine` only on the ≤ 3 most recently started pollable tasks; a tie goes to the later
    // SDK entry (the SDK lists oldest first).
    const lineIds = new Set(
      this.backgroundTaskLastLine
        ? tracker.live
            .map((t, i) => ({ t, i }))
            .filter(({ t }) => t.taskType === "local_bash")
            .sort((a, b) => startedOf(b.t.taskId).localeCompare(startedOf(a.t.taskId)) || b.i - a.i)
            .slice(0, TASK_LAST_LINE_MAX_TASKS)
            .map(({ t }) => t.taskId)
        : [],
    );
    return tracker.live.map((t) => {
      const toolName = tracker.toolNames.get(t.taskId);
      const toolUseId = tracker.toolUseIds?.get(t.taskId);
      const toolUse = toolUseId ? this.toolUseCache[toolUseId] : undefined;
      const tool = toolName ?? toolUse?.name;
      const input = (toolUse?.input ?? {}) as {
        run_in_background?: unknown;
        timeout?: unknown;
        timeout_ms?: unknown;
      };
      let timeoutMs: number | undefined;
      let persistent = false;
      if (tool === "Bash") {
        // Only an explicit background launch: a command moved to the background by Ctrl+B or by
        // its foreground timeout (`backgroundedByUser` / `timedOutAfterMs`) never had
        // `run_in_background: true`, and its `timeout` was the FOREGROUND bound, not a deadline.
        if (input.run_in_background === true)
          timeoutMs = clampTimeout(input.timeout, BASH_TIMEOUT_MAX_MS);
      } else if (tool === "Monitor") {
        const result = tracker.monitorResults?.get(t.taskId);
        if (result?.persistent === true || result?.timeoutMs === 0) {
          persistent = true;
        } else {
          timeoutMs =
            clampTimeout(result?.timeoutMs, MONITOR_TIMEOUT_MAX_MS) ??
            clampTimeout(input.timeout_ms, MONITOR_TIMEOUT_MAX_MS);
        }
      }
      const out = tracker.output?.get(t.taskId);
      const showOutput = out !== undefined && !out.stopped && out.outputBytes !== undefined;
      const showLine = showOutput && lineIds.has(t.taskId) && out.lastLine !== undefined;
      return {
        taskId: t.taskId,
        taskType: t.taskType,
        description: truncateUnits(t.description, TASK_DESCRIPTION_MAX_UNITS),
        startedAt: startedOf(t.taskId),
        ...(toolName && { toolName }),
        ...(timeoutMs !== undefined && { timeoutMs }),
        ...(persistent && { persistent: true as const }),
        ...(t.parentTaskId !== undefined && { parentTaskId: t.parentTaskId }),
        ...(showOutput && { outputBytes: out.outputBytes, outputChangedAt: out.outputChangedAt }),
        ...(showLine && { lastLine: out.lastLine, lastLineBytes: out.lastLineBytes }),
      };
    });
  }

  /**
   * `mode: "event"` — a membership or field change: sent unless the tasks (output fields aside)
   * equal the last DELIVERED payload's. `"keepalive"` — sent regardless (fresh `at`).
   * `"refresh"` — sent only when the tasks, output fields included, differ from the last delivered.
   */
  private async sendBackgroundTasks(
    sessionId: string,
    tracker: BackgroundTaskTracker,
    at: string,
    mode: "event" | "keepalive" | "refresh" = "event",
  ): Promise<void> {
    const params = {
      sessionId,
      at,
      keepaliveMs: BACKGROUND_TASKS_KEEPALIVE_MS,
      tasks: this.backgroundTaskPayloads(tracker, at),
    };
    capBackgroundTasksParams(params, this.logger);
    const key = JSON.stringify(params.tasks.map(withoutOutputFields));
    const fullKey = JSON.stringify(params.tasks);
    if (mode === "event" && key === tracker.lastSentKey) return;
    if (mode === "refresh" && fullKey === tracker.lastSentFullKey) return;
    try {
      await this.client.extNotification(BACKGROUND_TASKS_NOTIFICATION, params);
      // Recorded only once delivered: a failed send (above all of the EMPTY set, which would leave
      // the client believing work is live until its 15-min ceiling) is re-sent at the next event
      // instead of being deduplicated away (test-engineer D5, brick cec4c064). A failed refresh or
      // keepalive is the same: the next event sends whatever it carries, and the next tick retries.
      tracker.lastSentKey = key;
      tracker.lastSentFullKey = fullKey;
      tracker.lastSentAt = Date.now();
    } catch (err) {
      tracker.lastSentKey = undefined;
      this.logger.error(`Session ${sessionId}: failed to send background tasks:`, err);
    }
  }

  /** Run the 30 s poll / refresh timer exactly while the set is non-empty. */
  private syncBackgroundTimer(
    sessionId: string,
    session: Session,
    tracker: BackgroundTaskTracker,
  ): void {
    if (tracker.live.length === 0) {
      stopBackgroundTimer(tracker);
      return;
    }
    if (tracker.timer !== undefined) return;
    const timer = setInterval(() => {
      void this.backgroundTasksTick(sessionId, session, tracker);
    }, TASK_OUTPUT_POLL_MS);
    // Never what keeps the adapter process alive.
    timer.unref?.();
    tracker.timer = timer;
  }

  /**
   * One timer tick: poll output, then decide a refresh. Cadence (Contract 1): a keepalive after
   * {@link BACKGROUND_TASKS_KEEPALIVE_MS} without a delivered send; with `lastLine` on, a refresh
   * after ≥ {@link BACKGROUND_TASKS_REFRESH_MIN_MS} when output changed. Polling feeds the send and
   * never triggers one by itself; nothing here can delay a membership send (those go out from the
   * message loop on their own).
   */
  private async backgroundTasksTick(
    sessionId: string,
    session: Session,
    tracker: BackgroundTaskTracker,
  ): Promise<void> {
    if (
      this.sessions[sessionId] !== session ||
      session.backgroundTasks !== tracker ||
      tracker.live.length === 0
    ) {
      stopBackgroundTimer(tracker);
      return;
    }
    if (tracker.ticking) return;
    tracker.ticking = true;
    try {
      await this.pollTaskOutputs(session, tracker);
      if (tracker.timer === undefined || tracker.live.length === 0) return;
      const since = Date.now() - (tracker.lastSentAt ?? 0);
      const at = new Date().toISOString();
      if (since >= BACKGROUND_TASKS_KEEPALIVE_MS) {
        await this.sendBackgroundTasks(sessionId, tracker, at, "keepalive");
      } else if (this.backgroundTaskLastLine && since >= BACKGROUND_TASKS_REFRESH_MIN_MS) {
        await this.sendBackgroundTasks(sessionId, tracker, at, "refresh");
      }
    } finally {
      tracker.ticking = false;
    }
  }

  /**
   * `getTaskOutput` for every live `local_bash` task — the SDK's undeclared control request
   * (CONCEPTION §13.3 feature-detect and fail-soft). Detected once per query; each call raced
   * against {@link TASK_OUTPUT_TIMEOUT_MS} and shape-checked; a task that fails
   * {@link TASK_OUTPUT_MAX_FAILURES} times in a row is not polled again. Never throws.
   */
  private async pollTaskOutputs(session: Session, tracker: BackgroundTaskTracker): Promise<void> {
    if (tracker.pollQuery !== session.query) {
      tracker.pollQuery = session.query;
      tracker.canPoll =
        typeof (session.query as { getTaskOutput?: unknown }).getTaskOutput === "function";
      if (!tracker.canPoll && !loggedNoTaskOutput) {
        loggedNoTaskOutput = true;
        this.logger.log(
          "[claude-agent-acp] this Claude Agent SDK's query has no getTaskOutput: background-task output is not polled",
        );
      }
    }
    if (!tracker.canPoll) return;
    const query = session.query as unknown as { getTaskOutput(taskId: string): Promise<unknown> };
    const outputs = (tracker.output ??= new Map());
    await Promise.all(
      tracker.live
        .filter((t) => t.taskType === "local_bash")
        .map(async ({ taskId }) => {
          let state = outputs.get(taskId);
          if (!state) {
            state = { failures: 0, stopped: false };
            outputs.set(taskId, state);
          }
          if (state.stopped) return;
          let timer: ReturnType<typeof setTimeout> | undefined;
          let answer: ReturnType<typeof validTaskOutput>;
          try {
            answer = validTaskOutput(
              await Promise.race([
                query.getTaskOutput(taskId),
                new Promise((_, reject) => {
                  timer = setTimeout(
                    () => reject(new Error("getTaskOutput timed out")),
                    TASK_OUTPUT_TIMEOUT_MS,
                  );
                }),
              ]),
            );
          } catch {
            answer = undefined;
          } finally {
            clearTimeout(timer);
          }
          // The task left the set (or the set emptied) while the call ran: drop the answer.
          if (outputs.get(taskId) !== state) return;
          if (!answer) {
            state.failures += 1;
            if (state.failures >= TASK_OUTPUT_MAX_FAILURES) {
              state.stopped = true;
              this.logger.log(
                `[claude-agent-acp] getTaskOutput failed ${state.failures} times in a row for task ${taskId}: no longer polled`,
              );
            }
            return;
          }
          state.failures = 0;
          if (state.outputBytes !== answer.total_bytes) {
            state.outputBytes = answer.total_bytes;
            state.outputChangedAt = new Date().toISOString();
          }
          const line = lastOutputLine(answer.output);
          state.lastLine = line?.lastLine;
          state.lastLineBytes = line?.lastLineBytes;
        }),
    );
  }

  private async sendSessionState(sessionId: string, state: string): Promise<void> {
    try {
      await this.client.extNotification(SESSION_STATE_NOTIFICATION, {
        sessionId,
        at: new Date().toISOString(),
        state,
      });
    } catch (err) {
      this.logger.error(`Session ${sessionId}: failed to send session state:`, err);
    }
  }

  /**
   * `_meta.claudeCode` fields common to task_progress / task_<status> updates: the originating tool's
   * name and, for sub-agent tools only, the sub-agent identity.
   *
   * A background Bash or Monitor also raises task events, keyed by the same tool_use_id as its card.
   * Labelling those "Agent" with `subagentId = taskId` makes every consumer treat a shell command as a
   * sub-agent and rename its card, so the tool is resolved from `toolUseCache` and the sub-agent fields
   * are set only when it is Agent/Task. When the origin cannot be resolved (no tool_use_id — teammate
   * tasks — or an id absent from the cache) the legacy Agent shape is kept: that is the only caller that
   * cannot be told apart from a teammate, and acpx routes teammate output by `subagentId`.
   */
  private taskLifecycleMeta(
    toolUseId: string | undefined,
    taskId: string,
  ): {
    toolName: string;
    subagentId?: string;
    subagentName?: string;
    subagentColor?: string;
  } {
    const originTool = toolUseId ? this.toolUseCache[toolUseId]?.name : undefined;
    if (originTool !== undefined && originTool !== "Agent" && originTool !== "Task") {
      return { toolName: originTool };
    }
    const subagent = toolUseId ? this.subagentCache.get(toolUseId) : undefined;
    return {
      toolName: originTool ?? "Agent",
      subagentId: subagent?.agentId ?? taskId,
      subagentName: subagent?.name,
      subagentColor: subagent?.color,
    };
  }

  /**
   * Called when a task_progress system message arrives.
   * Emits a tool_call_update with status 'task_progress' so ACPX can observe subagent activity.
   */
  private async onTaskProgress(
    toolUseId: string | undefined,
    taskId: string,
    lastToolName: string | undefined,
    sessionId: string,
  ): Promise<void> {
    await this.client.sessionUpdate({
      sessionId,
      update: {
        _meta: {
          claudeCode: {
            ...this.taskLifecycleMeta(toolUseId, taskId),
            status: "task_progress",
            taskLastToolName: lastToolName,
          },
        } satisfies ToolUpdateMeta,
        toolCallId: toolUseId ?? taskId,
        sessionUpdate: "tool_call_update",
      },
    });
  }

  /**
   * Called when a task_notification system message arrives (task completed/failed/stopped).
   * Emits a tool_call_update with status 'task_completed', 'task_failed', or 'task_stopped'.
   */
  private async onTaskNotification(
    toolUseId: string | undefined,
    taskId: string,
    status: "completed" | "failed" | "stopped",
    sessionId: string,
  ): Promise<void> {
    await this.client.sessionUpdate({
      sessionId,
      update: {
        _meta: {
          claudeCode: {
            ...this.taskLifecycleMeta(toolUseId, taskId),
            status: `task_${status}`,
          },
        } satisfies ToolUpdateMeta,
        toolCallId: toolUseId ?? taskId,
        sessionUpdate: "tool_call_update",
      },
    });
  }

  /**
   * Called when a task_started system message arrives (in active prompt or idle).
   * Populates subagentCache and emits a tool_call_update with status 'teammate_spawned'.
   */
  private async onTeammateSpawned(
    toolUseId: string,
    taskId: string,
    description: string,
    sessionId: string,
  ): Promise<void> {
    const toolUse = this.toolUseCache[toolUseId];
    if (!toolUse || (toolUse.name !== "Agent" && toolUse.name !== "Task")) return;

    const input = toolUse.input as { name?: string; description?: string; color?: string };
    const agentName = (input.name || input.description || description).trim();
    this.subagentCache.set(toolUseId, {
      agentId: taskId,
      name: agentName,
      color: input.color,
    });

    await this.client.sessionUpdate({
      sessionId,
      update: {
        _meta: {
          claudeCode: {
            toolName: toolUse.name,
            status: "teammate_spawned",
            subagentId: taskId,
            subagentName: agentName,
            subagentColor: input.color,
          },
        } satisfies ToolUpdateMeta,
        toolCallId: toolUseId,
        sessionUpdate: "tool_call_update",
      },
    });
  }
}

function shouldEmitRawMessage(
  config: boolean | SDKMessageFilter[],
  message: { type: string; subtype?: string; origin?: SDKMessageOrigin },
): boolean {
  if (config === true) return true;
  if (config === false) return false;
  return config.some(
    (f) =>
      f.type === message.type &&
      (f.subtype === undefined || f.subtype === message.subtype) &&
      (f.origin === undefined || f.origin === message.origin?.kind),
  );
}

function sessionUsage(session: Session) {
  return {
    inputTokens: session.accumulatedUsage.inputTokens,
    outputTokens: session.accumulatedUsage.outputTokens,
    cachedReadTokens: session.accumulatedUsage.cachedReadTokens,
    cachedWriteTokens: session.accumulatedUsage.cachedWriteTokens,
    totalTokens:
      session.accumulatedUsage.inputTokens +
      session.accumulatedUsage.outputTokens +
      session.accumulatedUsage.cachedReadTokens +
      session.accumulatedUsage.cachedWriteTokens,
  };
}

/** Sum all four fields as a proxy for post-turn context occupancy: the current
 *  turn's output becomes next turn's input. Per the Anthropic API, input_tokens
 *  excludes cache tokens — cache_read and cache_creation are reported
 *  separately — so summing all four is not double-counting. */
function totalTokens(usage: UsageSnapshot): number {
  return (
    usage.input_tokens +
    usage.output_tokens +
    usage.cache_read_input_tokens +
    usage.cache_creation_input_tokens
  );
}

/**
 * Build the `data` payload attached to a `RequestError.internalError` when we
 * have a categorical error from the Claude SDK. Returns `undefined` when no
 * categorical error is available, matching the previous behavior of passing
 * `undefined` to `RequestError.internalError`.
 *
 * The `errorKind` field is a convention for ACP clients to dispatch on
 * without having to pattern-match the human-readable message text. Clients
 * that don't understand it fall back to the existing message-based rendering.
 */
function errorKindData(
  errorKind: SDKAssistantMessageError | undefined,
): { errorKind: SDKAssistantMessageError } | undefined {
  return errorKind ? { errorKind } : undefined;
}

/**
 * The error a `result` completes the prompt with, or `null` when the prompt
 * carries on. The prompt loop throws exactly this — and puts the turn-end
 * marker on the result's `usage_update` only when it is non-null — so the
 * marker can never disagree with whether the prompt actually ended there.
 */
function resultCompletionError(
  message: Extract<SDKMessage, { type: "result" }>,
  lastAssistantError: SDKAssistantMessageError | undefined,
): RequestError | null {
  switch (message.subtype) {
    case "success":
      if (message.result.includes("Please run /login")) {
        return RequestError.authRequired();
      }
      if (message.stop_reason === "max_tokens" || !message.is_error) return null;
      return RequestError.internalError(errorKindData(lastAssistantError), message.result);
    case "error_during_execution":
      if (message.stop_reason === "max_tokens" || !message.is_error) return null;
      return RequestError.internalError(
        errorKindData(lastAssistantError),
        message.errors.join(", ") || message.subtype,
      );
    case "error_max_budget_usd":
    case "error_max_turns":
    case "error_max_structured_output_retries":
      if (!message.is_error) return null;
      return RequestError.internalError(
        errorKindData(lastAssistantError),
        message.errors.join(", ") || message.subtype,
      );
    default:
      return null;
  }
}

/**
 * Classify a thrown (non-streamed) error into a categorical `errorKind` so
 * ACP clients can dispatch on a machine signal without falling back to
 * string matching.  This is the send-failure / thrown-query counterpart of
 * `errorKindData`, which handles the streamed `SDKAssistantMessage.error`
 * path.
 *
 * The SDK does not surface `SDKAssistantMessageError` on the thrown path;
 * classification is a best-effort heuristic using the typed fields present
 * on `@anthropic-ai/sdk` `APIError` subclasses (`type`, `status`) with a
 * message-text fallback for errors forwarded as plain Error instances.
 */
function errorKindFromThrown(error: Error): SDKAssistantMessageError | undefined {
  // APIError subclasses carry a `type` string from the JSON error body.
  const errWithFields = error as { type?: unknown; status?: unknown };
  if (typeof errWithFields.type === "string") {
    switch (errWithFields.type) {
      case "rate_limit_error":
        return "rate_limit";
      case "authentication_error":
      case "permission_error":
        return "authentication_failed";
      case "billing_error":
        return "billing_error";
      case "overloaded_error":
        return "overloaded";
      case "invalid_request_error":
        return "invalid_request";
      case "api_error":
      case "timeout_error":
        return "server_error";
      default:
        // An unrecognised type falls through to the status and message checks.
        break;
    }
  }

  // HTTP status fallback for API errors whose body type field is absent.
  if (typeof errWithFields.status === "number") {
    if (errWithFields.status === 429) return "rate_limit";
    if (errWithFields.status === 401 || errWithFields.status === 403)
      return "authentication_failed";
    if (errWithFields.status >= 500) return "server_error";
  }

  // Message-based heuristic for subscription/billing phrasings forwarded as
  // plain Error instances (e.g. "You've hit your monthly spend limit").
  const lower = error.message.toLowerCase();
  if (
    /\b429\b/.test(error.message) ||
    lower.includes("rate limit") ||
    lower.includes("quota exceeded") ||
    lower.includes("usage limit") ||
    lower.includes("session limit") ||
    lower.includes("weekly limit") ||
    lower.includes("monthly limit") ||
    lower.includes("spend limit") ||
    lower.includes("out of usage") ||
    /hit your\b[\s\S]*\blimit/.test(lower)
  ) {
    return "rate_limit";
  }
  if (
    lower.includes("credit balance") ||
    lower.includes("insufficient credit") ||
    lower.includes("billing")
  ) {
    return "billing_error";
  }
  if (lower.includes("authentication failed") || lower.includes("invalid api key")) {
    return "authentication_failed";
  }

  return undefined;
}

/** Project a nullable API usage object into our non-null snapshot shape.
 *  Both SDK message_start and assistant message `usage` have `number | null`
 *  cache fields; we coerce absent values to 0 so `totalTokens` never hits
 *  NaN. `input_tokens`/`output_tokens` are typed `number` by the SDK but
 *  synthetic or third-party-backend stream events have been observed emitting
 *  them as null/undefined — coerce those too so a malformed upstream event
 *  can't leak NaN into the wire `used` field. Delta events have different
 *  semantics (cumulative + prev fallback) and are handled inline. */
function snapshotFromUsage(usage: {
  input_tokens?: number | null;
  output_tokens?: number | null;
  cache_read_input_tokens?: number | null;
  cache_creation_input_tokens?: number | null;
}): UsageSnapshot {
  return {
    input_tokens: usage.input_tokens ?? 0,
    output_tokens: usage.output_tokens ?? 0,
    cache_read_input_tokens: usage.cache_read_input_tokens ?? 0,
    cache_creation_input_tokens: usage.cache_creation_input_tokens ?? 0,
  };
}

function createEnvForGateway(request?: GatewayAuthRequest) {
  if (!request?._meta) {
    return {};
  }
  const customHeaders = Object.entries(request._meta.gateway.headers)
    .map(([key, value]) => `${key}: ${value}`)
    .join("\n");

  if (request.methodId === "gateway-bedrock") {
    return {
      CLAUDE_CODE_USE_BEDROCK: "1",
      AWS_BEARER_TOKEN_BEDROCK: " ", // Must be non-empty to bypass pass configuration check
      ANTHROPIC_BEDROCK_BASE_URL: request._meta.gateway.baseUrl,
      ANTHROPIC_CUSTOM_HEADERS: customHeaders,
    };
  }
  return {
    ANTHROPIC_BASE_URL: request._meta.gateway.baseUrl,
    ANTHROPIC_CUSTOM_HEADERS: customHeaders,
    ANTHROPIC_AUTH_TOKEN: " ", // Must be specified to bypass claude login requirement
  };
}

/**
 * Build the list of permission modes the agent will advertise for the given
 * model. `auto` is gated by `ModelInfo.supportsAutoMode === true`, which is
 * the SDK's model-level availability signal. `undefined`/`false` both exclude
 * `auto`. `bypassPermissions` is still gated by `ALLOW_BYPASS`.
 */
function buildAvailableModes(modelInfo: ModelInfo | undefined): SessionModeState["availableModes"] {
  const modes: SessionModeState["availableModes"] = [];

  // Only advertise "auto" when the SDK reports the model supports it.
  if (modelInfo?.supportsAutoMode === true) {
    modes.push({
      id: "auto",
      name: "Auto",
      description: "Use a model classifier to approve/deny permission prompts",
    });
  }

  modes.push(
    {
      id: "default",
      name: "Default",
      description: "Standard behavior, prompts for dangerous operations",
    },
    {
      id: "acceptEdits",
      name: "Accept Edits",
      description: "Auto-accept file edit operations",
    },
    {
      id: "plan",
      name: "Plan Mode",
      description: "Planning mode, no actual tool execution",
    },
    {
      id: "dontAsk",
      name: "Don't Ask",
      description: "Don't prompt for permissions, deny if not pre-approved",
    },
  );

  if (ALLOW_BYPASS) {
    modes.push({
      id: "bypassPermissions",
      name: "Bypass Permissions",
      description: "Bypass all permission checks",
    });
  }

  return modes;
}

// Values the SDK `effortLevel` union can express. It notably omits "max" (an
// acpx effort level), which is one reason the env path below is authoritative.
function isSdkEffortLevel(value: string): value is "low" | "medium" | "high" | "xhigh" {
  return value === "low" || value === "medium" || value === "high" || value === "xhigh";
}

// Apply a session's reasoning-effort pin so it actually wins at the harness.
//
// The box user settings inject `CLAUDE_CODE_EFFORT_LEVEL` via the settings `env`
// block, and the harness re-applies that `env` block to its process env EVERY
// turn. That env var is the TOP effort authority — above the flag-tier
// `effortLevel` KEY — so a session's effort pin silently loses to the box
// default (`high`) unless we fight env with env at a higher tier. We inject the
// pin as a FLAG-tier `env` block (the highest user-controlled settings tier),
// which overrides the user-tier env in the per-turn re-application. The env path
// also accepts "max", which the SDK `effortLevel` union omits. (brick 5f35da58)
//
// `applyFlagSettings` shallow-merges top-level keys; `null` clears a key from
// the flag layer, while `undefined` is dropped during JSON transport and has no
// effect — so the no-pin path sends explicit `null`s to actually clear.
async function applyEffortToSdk(query: Query, value: string | undefined): Promise<void> {
  if (value === undefined || value === "default") {
    // Unpinned / default: clear both the flag-layer env override and the
    // effortLevel key so the box/user settings default keeps governing. `env`
    // is a single top-level flag key and the adapter sets no other flag-env
    // keys, so clearing the whole key is exact; read-modify-write if that ever
    // changes.
    await query.applyFlagSettings({ env: null, effortLevel: null });
    return;
  }
  await query.applyFlagSettings({
    // Authoritative: beats the re-applied user-tier env, and accepts "max".
    env: { CLAUDE_CODE_EFFORT_LEVEL: value },
    // Keep the effortLevel key coherent for label/clamp paths, but only for
    // values the SDK union can express (it omits "max").
    ...(isSdkEffortLevel(value) && { effortLevel: value }),
  });
}

function buildConfigOptions(
  modes: SessionModeState,
  models: SessionModelState,
  modelInfos: ModelInfo[],
  currentEffortLevel?: string,
  outputStyles?: { current?: string; available?: string[] },
): SessionConfigOption[] {
  const options: SessionConfigOption[] = [
    {
      id: "mode",
      name: "Mode",
      description: "Session permission mode",
      category: "mode",
      type: "select",
      currentValue: modes.currentModeId,
      options: modes.availableModes.map((m) => ({
        value: m.id,
        name: m.name,
        description: m.description,
      })),
    },
    {
      id: "model",
      name: "Model",
      description: "AI model to use",
      category: "model",
      type: "select",
      currentValue: models.currentModelId,
      options: models.availableModels.map((m) => ({
        value: m.modelId,
        name: m.name,
        description: m.description ?? undefined,
      })),
    },
  ];

  // Add effort level option based on the currently selected model. Tolerate a
  // `[1m]` hint on currentModelId that the base entry lacks (a mid-session
  // switch stores "sonnet[1m]" while modelInfos may hold only "sonnet").
  const currentModelInfo = findModelInfoById(modelInfos, models.currentModelId);
  const supportedLevels = currentModelInfo?.supportsEffort
    ? (currentModelInfo.supportedEffortLevels ?? [])
    : [];

  if (supportedLevels.length > 0) {
    const effortOptions = [
      { value: "default", name: "Default" },
      ...supportedLevels.map((level) => ({
        value: level,
        name: level
          .split(/[_-]/)
          .map((part) => (part ? part.charAt(0).toUpperCase() + part.slice(1) : part))
          .join(" "),
      })),
    ];

    const includes = (l: string) => l === "default" || (supportedLevels as string[]).includes(l);
    const validEffort =
      currentEffortLevel && includes(currentEffortLevel) ? currentEffortLevel : "default";

    options.push({
      id: "effort",
      name: "Effort",
      description: "Available effort levels for this model",
      category: "thought_level",
      type: "select",
      currentValue: validEffort,
      options: effortOptions,
    });
  }

  // Output style (brick 4d16ab8b A5/A9). Advertised ONLY when the harness
  // enumerated at least one style. An empty list must advertise NOTHING: the
  // advertisement IS the capability signal every other layer derives support
  // from, so an empty dropdown would read as "supported, no choices" instead of
  // "this harness has no output styles".
  //
  // ⚠️ The advertised `currentValue` is CLAMPED into the advertised list, and
  // that is a hard requirement, not tidiness. Claude Code accepts an unknown
  // style name and echoes it back as active (measured, PROBES P3), so the value
  // arriving here is NOT guaranteed to be real. Advertising it verbatim would
  // put a `currentValue` outside `options` on the wire — a control that reports
  // a style the session does not have. Clamp to the harness default when the
  // reported value is not a member; the caller logs the rejection.
  //
  // The list is never hardcoded: it is whatever this harness enumerated. On
  // `claude 2.1.239` that is FOUR built-ins (`default`, `Proactive`,
  // `Explanatory`, `Learning`) — `Concise` is documented upstream but absent
  // here — plus any custom/house style files it discovered.
  const availableStyles = outputStyles?.available ?? [];
  if (availableStyles.length > 0) {
    const reported = outputStyles?.current;
    const currentStyle =
      reported !== undefined && availableStyles.includes(reported)
        ? reported
        : (availableStyles.find((s) => s === DEFAULT_OUTPUT_STYLE_ID) ?? availableStyles[0]);

    options.push({
      id: OUTPUT_STYLE_CONFIG_ID,
      name: "Output style",
      description: "Response role, tone and format",
      category: "mode",
      type: "select",
      currentValue: currentStyle,
      options: availableStyles.map((style) => ({
        value: style,
        // The id IS the display name (a style's `name:` frontmatter). Do not
        // title-case or otherwise rewrite it — `default` is deliberately
        // lowercase and custom names carry their own capitalisation.
        name: style,
      })),
    });
  }

  return options;
}

// Claude Code CLI persists display strings like "opus[1m]" in settings,
// but the SDK model list uses IDs like "claude-opus-4-6-1m".
const MODEL_CONTEXT_HINT_PATTERN = /\[(\d+m)\]$/i;

// Captures a model family version such as `4-6` or `4.7` so we can keep
// `claude-opus-4-6` from being copied onto the SDK's `opus` alias when that
// alias currently resolves to a different family version (e.g. Opus 4.7).
const MODEL_FAMILY_VERSION_PATTERN = /\b(\d+)[-.](\d+)\b/;

function extractModelFamilyVersion(s: string): string | null {
  const match = s.match(MODEL_FAMILY_VERSION_PATTERN);
  return match ? `${match[1]}.${match[2]}` : null;
}

function modelVersionsCompatible(preference: string, candidate: ModelInfo): boolean {
  const preferred = extractModelFamilyVersion(preference);
  if (!preferred) return true;
  const candidateVersion =
    extractModelFamilyVersion(candidate.value) ??
    extractModelFamilyVersion(candidate.displayName) ??
    extractModelFamilyVersion(candidate.description);
  if (!candidateVersion) return true;
  return preferred === candidateVersion;
}

function tokenizeModelPreference(model: string): { tokens: string[]; contextHint?: string } {
  const lower = model.trim().toLowerCase();
  const contextHint = lower.match(MODEL_CONTEXT_HINT_PATTERN)?.[1]?.toLowerCase();

  const normalized = lower.replace(MODEL_CONTEXT_HINT_PATTERN, " $1 ");
  const rawTokens = normalized.split(/[^a-z0-9]+/).filter(Boolean);
  const tokens = rawTokens
    .map((token) => {
      if (token === "opusplan") return "opus";
      if (token === "best" || token === "default") return "";
      return token;
    })
    .filter((token) => token && token !== "claude")
    .filter((token) => /[a-z]/.test(token) || token.endsWith("m"));

  return { tokens, contextHint };
}

function scoreModelMatch(model: ModelInfo, tokens: string[], contextHint?: string): number {
  const haystack = `${model.value} ${model.displayName}`.toLowerCase();
  let score = 0;
  for (const token of tokens) {
    if (haystack.includes(token)) {
      score += token === contextHint ? 3 : 1;
    }
  }
  return score;
}

function resolveModelPreference(models: ModelInfo[], preference: string): ModelInfo | null {
  const trimmed = preference.trim();
  if (!trimmed) return null;

  const lower = trimmed.toLowerCase();

  // Exact match on value or display name
  const directMatch = models.find(
    (model) =>
      model.value === trimmed ||
      model.value.toLowerCase() === lower ||
      model.displayName.toLowerCase() === lower,
  );
  if (directMatch) return directMatch;

  // Substring match
  const includesMatch = models.find((model) => {
    if (!modelVersionsCompatible(trimmed, model)) return false;
    const value = model.value.toLowerCase();
    const display = model.displayName.toLowerCase();
    return value.includes(lower) || display.includes(lower) || lower.includes(value);
  });
  if (includesMatch) return includesMatch;

  // Tokenized matching for aliases like "opus[1m]"
  const { tokens, contextHint } = tokenizeModelPreference(trimmed);
  if (tokens.length === 0) return null;

  let bestMatch: ModelInfo | null = null;
  let bestScore = 0;
  for (const model of models) {
    if (!modelVersionsCompatible(trimmed, model)) continue;
    const score = scoreModelMatch(model, tokens, contextHint);
    if (0 < score && (!bestMatch || bestScore < score)) {
      bestMatch = model;
      bestScore = score;
    }
  }

  return bestMatch;
}

/**
 * Preserve an explicit `[1m]` (or other `[<n>m]`) context hint on the model id
 * that is actually handed to the Claude Code binary via `query.setModel(...)`.
 *
 * `resolveModelPreference` matches the base `ModelInfo` for alias lookups and
 * returns its bare `.value` ("sonnet"), dropping the `[1m]` suffix. But the
 * binary is the authority on `[1m]`: it strips `(\[1m\])+$` itself and enables
 * the long-context beta (`anthropic-beta: context-1m-2025-08-07`) for the base
 * model. If we forward the stripped base, the binary runs the model at its 200k
 * default even though the picker/label promised 1M — the exact defect this fixes.
 *
 * So: when the *requested* id carried a context hint, re-attach it to the
 * resolved base (unless the base already carries one). A requested id WITHOUT a
 * hint is returned untouched — we never fabricate long-context for a plain pick.
 */
export function effectiveRunModelId(requested: string, resolvedBase: string): string {
  const hint = requested.match(MODEL_CONTEXT_HINT_PATTERN)?.[1];
  if (!hint) return resolvedBase;
  // The resolved base may ALREADY denote this context tier — either bracketed
  // ("sonnet[1m]") or as a concrete id ("claude-opus-4-6-1m"). Both forms carry
  // the hint as a `\b<hint>\b` token; don't double-append (a doubled suffix
  // would defeat the binary's `(\[1m\])+$` strip and inferContextWindowFromModel
  // already matches either form). `hint` is `\d+m`, so it is regex-safe.
  if (new RegExp(`\\b${hint}\\b`, "i").test(resolvedBase)) return resolvedBase;
  return `${resolvedBase}[${hint}]`;
}

/**
 * Look up the `ModelInfo` for a stored/current model id, tolerating a `[1m]`
 * context hint the advertised base entry does not carry. A mid-session switch
 * stores the `[1m]` run value as `currentModelId` (so the reported window is
 * 1M), but `session.modelInfos` may hold only the base entry (e.g. a session
 * started on "default" then switched to "sonnet[1m]"). Fall back to the alias
 * resolver so effort/mode gating keeps keying on the base model's capabilities.
 */
function findModelInfoById(modelInfos: ModelInfo[], id: string): ModelInfo | undefined {
  return (
    modelInfos.find((m) => m.value === id) ?? resolveModelPreference(modelInfos, id) ?? undefined
  );
}

function resolveSettingsModel(
  models: ModelInfo[],
  settingsModel: unknown,
  logger: Logger,
): ModelInfo | null {
  if (settingsModel === undefined) {
    return null;
  }
  if (typeof settingsModel !== "string") {
    const typeLabel = settingsModel === null ? "null" : typeof settingsModel;
    logger.error(`Ignoring model from settings: expected a string, got ${typeLabel}.`);
    return null;
  }
  return resolveModelPreference(models, settingsModel);
}

/** Advertised id / alias for the Claude "fable" model. The bundled Claude Code
 *  binary resolves this alias to the concrete `claude-fable-5` (CC ≥2.1.172),
 *  so clients pin the stable `fable` while the SDK runs `claude-fable-5`. */
const FABLE_MODEL_ID = "fable";
const OPUS_MODEL_ID = "opus";

/**
 * The modern Claude reasoning-effort ladder that Fable 5 and Opus 4.x fully
 * support (verified against the claude-api skill: low/medium/high/xhigh/max, GA).
 *
 * Both `fable` and `opus` are INJECTED into the advertised model list (the SDK
 * never surfaces `fable`, and `opus` only when the resolved list lacks it), so —
 * unlike SDK-surfaced models, which arrive with their effort capability already
 * populated — the injected `ModelInfo` must supply it. Advertising this ladder is
 * what keeps the effort config option alive across a mid-session switch to fable
 * or opus, so `setSessionConfigOption("effort", ...)` succeeds instead of
 * throwing "Unknown config option: effort" (surfaced to the user as an "internal
 * error"). Shared by both injections to avoid drift. (brick 2a928fd7)
 *
 * Typed against the SDK union so any future divergence of the effort ladder is a
 * compile error, not a silent mismatch with buildConfigOptions' label/clamp path.
 */
const INJECTED_MODEL_EFFORT_LEVELS: NonNullable<ModelInfo["supportedEffortLevels"]> = [
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
];

/**
 * Additively advertise the Claude "fable" model on top of the resolved
 * SDK/allowlist model set.
 *
 * Why this is needed: the bundled Claude Code binary is entitled to RUN fable
 * for our Claude Max accounts (forcing `--model claude-fable-5`/`fable` runs a
 * turn), but a server-side launch gate omits fable from the advertised model
 * menu — `initializationResult.models` / `supportedModels()` never list it,
 * even on the latest SDK. The acpx client-side support gate
 * (`assertRequestedModelSupported`) rejects any `--model` value the agent did
 * not advertise, so without this injection `--model fable` cannot be selected.
 *
 * Properties (all required by the design):
 * - **Additive** — the full base set (Default + sonnet/sonnet[1m]/haiku/
 *   opus[1m], or whatever the SDK/allowlist resolved) is preserved untouched.
 *   No restrict-list drift: if Anthropic adds or renames a base model it still
 *   flows through.
 * - **Idempotent** — a no-op if `fable` is already advertised. The SDK never
 *   surfaces it today; a future SDK that does would not get a duplicate, and
 *   we never collide with an existing entry (`resolveModelPreference(base,
 *   "fable")` returns `null` against the base set — there is no fuzzy match
 *   against sonnet/haiku/opus).
 * - **Resume-stable** — because the caller runs this on EVERY init (new AND
 *   resume, via the shared `createSession` path), the advertised id stays the
 *   literal `fable` on reconnect. We never rely on the SDK to surface fable, so
 *   unlike the removed `opus[1m]` the advertised value does not drift to the
 *   resolved concrete id (`claude-fable-5`) on resume — which is what kept the
 *   acpx replay gate accepting the persisted `fable` alias.
 */
export function injectFableModel(
  state: SessionModelState,
  modelInfos: ModelInfo[],
): { state: SessionModelState; modelInfos: ModelInfo[] } {
  if (modelInfos.some((m) => m.value === FABLE_MODEL_ID)) {
    return { state, modelInfos };
  }
  const fableInfo: ModelInfo = {
    value: FABLE_MODEL_ID,
    displayName: "Fable",
    description: "Fable (1M context)",
    // Fable 5 supports the full reasoning-effort ladder. Without this the effort
    // config option is dropped on a mid-session switch to fable, and the next
    // effort set throws "Unknown config option: effort". (brick 2a928fd7)
    supportsEffort: true,
    supportedEffortLevels: INJECTED_MODEL_EFFORT_LEVELS,
  };
  return {
    state: {
      ...state,
      availableModels: [
        ...state.availableModels,
        {
          modelId: fableInfo.value,
          name: fableInfo.displayName,
          description: fableInfo.description,
        },
      ],
    },
    modelInfos: [...modelInfos, fableInfo],
  };
}

export function injectOpusModel(
  state: SessionModelState,
  modelInfos: ModelInfo[],
): { state: SessionModelState; modelInfos: ModelInfo[] } {
  if (modelInfos.some((m) => m.value === OPUS_MODEL_ID)) {
    return { state, modelInfos };
  }
  const opusInfo: ModelInfo = {
    value: OPUS_MODEL_ID,
    displayName: "Opus",
    // Version-neutral on purpose. The `opus` alias tracks whatever the bundled
    // binary resolves it to — `claude-opus-5` on CC 2.1.219 (verified: an `opus`
    // pin serves `claude-opus-5`), `claude-opus-4-8` before it — so a hardcoded
    // vintage ("Opus 4.8") rots on every model bump (this string was stale the
    // moment the SDK went 0.3.172 → 0.3.219). "Opus" survives future bumps.
    // MUST NOT contain a "1M context" phrase: `inferContextWindowFromModel`
    // reads this description to keep the `opus` alias at the 200k default,
    // distinct from `default`/`opus[1m]` (whose descriptions carry "1M context").
    description: "Opus",
    // The Opus family supports the full reasoning-effort ladder — same latent
    // defect as fable: without this the effort option is dropped on a mid-session
    // switch to opus and the next effort set throws. (brick 2a928fd7)
    supportsEffort: true,
    supportedEffortLevels: INJECTED_MODEL_EFFORT_LEVELS,
  };
  return {
    state: {
      ...state,
      availableModels: [
        ...state.availableModels,
        {
          modelId: opusInfo.value,
          name: opusInfo.displayName,
          description: opusInfo.description,
        },
      ],
    },
    modelInfos: [...modelInfos, opusInfo],
  };
}

/**
 * Restrict the SDK's model list to the user's `availableModels` allowlist
 * (already merged-and-deduped across settings sources by `SettingsManager`).
 * The user's exact entries become the model IDs surfaced via configOptions
 * and passed to `setModel`, which prevents Claude Code from silently
 * substituting a date-pinned variant (e.g. `haiku` →
 * `claude-haiku-4-5-20251001`) that the user may not have access to.
 *
 * Display info and capability flags are copied from the closest SDK match so
 * the UI still renders sensible names and effort levels.
 *
 * Semantics from https://code.claude.com/docs/en/model-config#restrict-model-selection:
 * - `undefined` is handled by the caller (no allowlist applied).
 * - The Default option is unaffected by `availableModels` — it always remains
 *   available, even when the allowlist is `[]`.
 */
function applyAvailableModelsAllowlist(sdkModels: ModelInfo[], allowlist: string[]): ModelInfo[] {
  // Default is always preserved per the docs. Synthesize one if the SDK
  // didn't surface it so downstream code (e.g. `getAvailableModels` picking
  // `models[0]` as a fallback) still has something to work with.
  const defaultModel = sdkModels.find((m) => m.value === "default") ?? {
    value: "default",
    displayName: "Default",
    description: "",
  };
  const result: ModelInfo[] = [defaultModel];
  const seen = new Set<string>([defaultModel.value]);

  const sdkModelsWithoutDefault = sdkModels.filter((m) => m.value !== "default");

  for (const entry of allowlist) {
    const trimmed = entry.trim();
    if (!trimmed || seen.has(trimmed)) continue;

    const sdkMatch = resolveModelPreference(sdkModelsWithoutDefault, trimmed);
    if (sdkMatch) {
      result.push({ ...sdkMatch, value: trimmed });
    } else {
      result.push({ value: trimmed, displayName: trimmed, description: "" });
    }
    seen.add(trimmed);
  }

  return result;
}

async function getAvailableModels(
  query: Query,
  models: ModelInfo[],
  sdkModels: ModelInfo[],
  settingsManager: SettingsManager,
  logger: Logger,
): Promise<{ state: SessionModelState; modelInfos: ModelInfo[] }> {
  const settings = settingsManager.getSettings();

  let currentModel = models[0];
  let resolvedFromInput: string | undefined;

  // Model priority (highest to lowest):
  // 1. ANTHROPIC_MODEL environment variable
  // 2. settings.model (user configuration)
  // 3. models[0] (default first model)
  if (process.env.ANTHROPIC_MODEL) {
    const match = resolveModelPreference(models, process.env.ANTHROPIC_MODEL);
    if (match) {
      currentModel = match;
      resolvedFromInput = process.env.ANTHROPIC_MODEL;
    }
  } else if (typeof settings.model === "string") {
    const match = resolveSettingsModel(models, settings.model, logger);
    if (match) {
      currentModel = match;
      resolvedFromInput = settings.model;
    }
  }

  // Skip the setModel round-trip when we can prove the SDK has already landed
  // on the same model. Two cases qualify:
  //  (a) No override applied — currentModel stayed at models[0]; the SDK is on
  //      its own default and we have nothing to sync.
  //  (b) The resolver returned the user's input verbatim AND that value exists
  //      in the SDK's original model list — meaning no fuzzy match or
  //      allowlist rewrite was involved, and the SDK (which reads the same
  //      ANTHROPIC_MODEL / settings.json) will have arrived at the same entry.
  // Anything else (fuzzy match, allowlist-synthesized value, alias) gets a
  // setModel call so we don't drift from the user's intended pin.
  const sdkSawSameValue = sdkModels.some((m) => m.value === currentModel.value);
  const userInputWasFuzzyMatch =
    resolvedFromInput !== undefined && currentModel.value !== resolvedFromInput;
  if (resolvedFromInput === undefined) {
    // Box-default config (no ANTHROPIC_MODEL / settings.model override). ACTIVELY
    // reset the SDK to its own default model instead of skipping setModel. On
    // session/new this is a no-op (the SDK is already on its default); on
    // session/resume it CLEARS a `/model <x>` slash command the SDK persisted and
    // replayed from the transcript, so the live serving model matches the
    // advertised "default" (box default == Opus 4.8 / 1M) rather than a stale pin.
    // The literal string "default" is NOT a real model id; `undefined` is the
    // SDK's documented "use the default" (sdk.d.ts: setModel(model?: string) —
    // "or undefined to use the default").
    await query.setModel(undefined);
  } else {
    // Concrete override resolved from input: skip only when the SDK already landed
    // on the exact same value (no fuzzy/alias rewrite). Unchanged from before.
    const skipSetModel = !userInputWasFuzzyMatch && sdkSawSameValue;
    if (!skipSetModel) {
      // Preserve an explicit `[1m]` context hint from the resolved input so a
      // session created/resumed on a "sonnet[1m]"/"opus[1m]" pin runs the
      // long-context beta from the start. `resolveModelPreference` strips the
      // suffix down to the base ModelInfo; the binary re-derives it. Without
      // this the adapter advertises 1M (via the relabel below) while the SDK
      // silently runs the base model at 200k.
      await query.setModel(effectiveRunModelId(resolvedFromInput, currentModel.value));
    }
  }

  // Keep the advertised model id STABLE for the user's pinned model across
  // session/new and session/resume. On session/new the SDK surfaces the
  // user's configured alias verbatim as a model value (e.g. "opus[1m]"), but
  // on session/resume the on-disk Claude Code session is pinned to the
  // resolved concrete id, so the SDK surfaces that instead (e.g.
  // "claude-opus-4-8[1m]"). A generic ACP client (acpx) persists the alias it
  // first saw and re-asserts it against the advertised set on every reconnect
  // via an exact-string match; if we let the advertised value drift to the
  // resolved id on resume, that gate rejects the still-valid alias and the
  // session can no longer be revived. So when the user's configured input
  // fuzzily resolved to a different concrete id, re-label that one resolved
  // entry under the alias the user/SDK uses on new. `setModel` above already
  // received the resolved `currentModel.value`, so this only affects what we
  // advertise — not what the SDK runs. The relabeled list is returned as
  // `modelInfos` so downstream consumers (configOptions, effort gating,
  // setModel lookups) stay consistent with the advertised ids. Robust across
  // future model bumps: "opus[1m]" keeps working when the resolved id changes.
  let advertisedModels = models;
  let advertisedCurrentId = currentModel.value;
  if (userInputWasFuzzyMatch && resolvedFromInput) {
    const aliasAlreadyAdvertised = models.some((m) => m.value === resolvedFromInput);
    if (!aliasAlreadyAdvertised) {
      advertisedModels = models.map((model) =>
        model.value === currentModel.value ? { ...model, value: resolvedFromInput } : model,
      );
      advertisedCurrentId = resolvedFromInput;
    }
  }

  return {
    state: {
      availableModels: advertisedModels.map((model) => ({
        modelId: model.value,
        name: model.displayName,
        description: model.description,
      })),
      currentModelId: advertisedCurrentId,
    },
    modelInfos: advertisedModels,
  };
}

function getAvailableSlashCommands(commands: SlashCommand[]): AvailableCommand[] {
  const UNSUPPORTED_COMMANDS = [
    "clear",
    "cost",
    "keybindings-help",
    "login",
    "logout",
    "output-style:new",
    "release-notes",
    "todos",
  ];

  return commands
    .map((command) => {
      const input = command.argumentHint
        ? {
            hint: Array.isArray(command.argumentHint)
              ? command.argumentHint.join(" ")
              : command.argumentHint,
          }
        : null;
      let name = command.name;
      if (command.name.endsWith(" (MCP)")) {
        name = `mcp:${name.replace(" (MCP)", "")}`;
      }
      return {
        name,
        description: command.description || "",
        input,
      };
    })
    .filter((command: AvailableCommand) => !UNSUPPORTED_COMMANDS.includes(command.name));
}

function formatUriAsLink(uri: string): string {
  try {
    if (uri.startsWith("file://")) {
      const path = uri.slice(7); // Remove "file://"
      const name = path.split("/").pop() || path;
      return `[@${name}](${uri})`;
    } else if (uri.startsWith("zed://")) {
      const parts = uri.split("/");
      const name = parts[parts.length - 1] || uri;
      return `[@${name}](${uri})`;
    }
    return uri;
  } catch {
    return uri;
  }
}

export function promptToClaude(prompt: PromptRequest): SDKUserMessage {
  const content: any[] = [];
  const context: any[] = [];

  for (const chunk of prompt.prompt) {
    switch (chunk.type) {
      case "text": {
        let text = chunk.text;
        // change /mcp:server:command args -> /server:command (MCP) args
        const mcpMatch = text.match(/^\/mcp:([^:\s]+):(\S+)(?:\s(.*))?$/);
        if (mcpMatch) {
          const [, server, command, args] = mcpMatch;
          text = `/${server}:${command} (MCP)${args ? ` ${args}` : ""}`;
        }
        content.push({ type: "text", text });
        break;
      }
      case "resource_link": {
        const formattedUri = formatUriAsLink(chunk.uri);
        content.push({
          type: "text",
          text: formattedUri,
        });
        break;
      }
      case "resource": {
        if ("text" in chunk.resource) {
          const formattedUri = formatUriAsLink(chunk.resource.uri);
          content.push({
            type: "text",
            text: formattedUri,
          });
          context.push({
            type: "text",
            text: `\n<context ref="${chunk.resource.uri}">\n${chunk.resource.text}\n</context>`,
          });
        }
        // Ignore blob resources (unsupported)
        break;
      }
      case "image":
        if (chunk.data) {
          content.push({
            type: "image",
            source: {
              type: "base64",
              data: chunk.data,
              media_type: chunk.mimeType,
            },
          });
        } else if (chunk.uri && chunk.uri.startsWith("http")) {
          content.push({
            type: "image",
            source: {
              type: "url",
              url: chunk.uri,
            },
          });
        }
        break;
      // Ignore audio and other unsupported types
      default:
        break;
    }
  }

  content.push(...context);

  return {
    type: "user",
    message: {
      role: "user",
      content: content,
    },
    session_id: prompt.sessionId,
    parent_tool_use_id: null,
  };
}

/**
 * Convert an SDKAssistantMessage (Claude) to a SessionNotification (ACP).
 * Only handles text, image, and thinking chunks for now.
 */
export function toAcpNotifications(
  content: string | ContentBlockParam[] | BetaContentBlock[] | BetaRawContentBlockDelta[],
  role: "assistant" | "user",
  sessionId: string,
  toolUseCache: ToolUseCache,
  client: AgentSideConnection,
  logger: Logger,
  options?: {
    registerHooks?: boolean;
    clientCapabilities?: ClientCapabilities;
    parentToolUseId?: string | null;
    cwd?: string;
    taskState?: TaskState;
    subagentCache?: Map<string, SubagentInfo>;
    claudeUuid?: string;
  },
): SessionNotification[] {
  const taskState = options?.taskState ?? new Map();
  const registerHooks = options?.registerHooks !== false;
  const supportsTerminalOutput = options?.clientCapabilities?._meta?.["terminal_output"] === true;
  if (typeof content === "string") {
    const update: SessionNotification["update"] = {
      sessionUpdate: role === "assistant" ? "agent_message_chunk" : "user_message_chunk",
      content: {
        type: "text",
        text: content,
      },
    };

    if (options?.parentToolUseId) {
      const subagent = options.subagentCache?.get(options.parentToolUseId);
      update._meta = {
        ...update._meta,
        claudeCode: {
          ...(update._meta?.claudeCode || {}),
          parentToolUseId: options.parentToolUseId,
          ...(subagent
            ? {
                subagentId: subagent.agentId,
                subagentName: subagent.name,
                ...(subagent.color !== undefined ? { subagentColor: subagent.color } : {}),
              }
            : {}),
        },
      };
    }
    if (options?.claudeUuid) {
      update._meta = {
        ...update._meta,
        claudeUuid: options.claudeUuid,
      };
    }

    return [{ sessionId, update }];
  }

  const output = [];
  // Only handle the first chunk for streaming; extend as needed for batching
  for (const chunk of content) {
    let update: SessionNotification["update"] | null = null;
    switch (chunk.type) {
      case "text":
      case "text_delta":
        update = {
          sessionUpdate: role === "assistant" ? "agent_message_chunk" : "user_message_chunk",
          content: {
            type: "text",
            text: chunk.text,
          },
        };
        break;
      case "image":
        update = {
          sessionUpdate: role === "assistant" ? "agent_message_chunk" : "user_message_chunk",
          content: {
            type: "image",
            data: chunk.source.type === "base64" ? chunk.source.data : "",
            mimeType: chunk.source.type === "base64" ? chunk.source.media_type : "",
            uri: chunk.source.type === "url" ? chunk.source.url : undefined,
          },
        };
        break;
      case "thinking":
      case "thinking_delta":
        update = {
          sessionUpdate: "agent_thought_chunk",
          content: {
            type: "text",
            text: chunk.thinking,
          },
        };
        break;
      case "tool_use":
      case "server_tool_use":
      case "mcp_tool_use": {
        const alreadyCached = chunk.id in toolUseCache;
        toolUseCache[chunk.id] = chunk;
        if (chunk.name === "TodoWrite") {
          // @ts-expect-error - sometimes input is empty object or undefined
          if (Array.isArray(chunk.input?.todos)) {
            update = {
              sessionUpdate: "plan",
              entries: planEntries(chunk.input as { todos: ClaudePlanEntry[] }),
            };
          }
        } else if (
          chunk.name === "TaskCreate" ||
          chunk.name === "TaskUpdate" ||
          chunk.name === "TaskList" ||
          chunk.name === "TaskGet"
        ) {
          // Task* tool_use is suppressed; the plan update is emitted at
          // tool_result time once we have the task ID (for TaskCreate) and
          // confirmation that the change took effect.
        } else {
          // Only register hooks on first encounter to avoid double-firing
          if (registerHooks && !alreadyCached) {
            registerHookCallback(chunk.id, {
              onPostToolUseHook: async (toolUseId, toolInput, toolResponse) => {
                const toolUse = toolUseCache[toolUseId];
                if (toolUse) {
                  // Both `Edit` and `Write` produce a structuredPatch in their
                  // PostToolUse tool_response. For Edit the diff replaces the
                  // optimistic content built at tool_use time. For Write the
                  // optimistic content (built from `input.content` alone with
                  // `oldText: null`) shows "creation" semantics regardless of
                  // whether the file existed; the structuredPatch from the
                  // hook lets us emit the real diff for `type: "update"`. The
                  // helper returns `{}` if the response shape isn't usable.
                  const editDiff =
                    toolUse.name === "Edit" || toolUse.name === "Write"
                      ? toolUpdateFromDiffToolResponse(toolResponse)
                      : {};
                  const update: SessionNotification["update"] = {
                    _meta: {
                      claudeCode: {
                        toolResponse,
                        toolName: toolUse.name,
                      },
                    } satisfies ToolUpdateMeta,
                    toolCallId: toolUseId,
                    sessionUpdate: "tool_call_update",
                    ...editDiff,
                  };
                  await client.sessionUpdate({
                    sessionId,
                    update,
                  });
                } else {
                  logger.error(
                    `[claude-agent-acp] Got a tool response for tool use that wasn't tracked: ${toolUseId}`,
                  );
                }
              },
            });
          }

          let rawInput;
          try {
            rawInput = JSON.parse(JSON.stringify(chunk.input));
          } catch {
            // ignore if we can't turn it to JSON
          }

          if (alreadyCached) {
            // Second encounter (full assistant message after streaming) —
            // send as tool_call_update to refine the existing tool_call
            // rather than emitting a duplicate tool_call.
            update = {
              _meta: {
                claudeCode: {
                  toolName: chunk.name,
                },
              } satisfies ToolUpdateMeta,
              toolCallId: chunk.id,
              sessionUpdate: "tool_call_update",
              rawInput,
              ...toolInfoFromToolUse(chunk, supportsTerminalOutput, options?.cwd),
            };
          } else {
            // First encounter (streaming content_block_start or replay) —
            // send as tool_call with terminal_info for Bash tools.
            update = {
              _meta: {
                claudeCode: {
                  toolName: chunk.name,
                },
                ...(chunk.name === "Bash" && supportsTerminalOutput
                  ? { terminal_info: { terminal_id: chunk.id } }
                  : {}),
              } satisfies ToolUpdateMeta,
              toolCallId: chunk.id,
              sessionUpdate: "tool_call",
              rawInput,
              status: "pending",
              ...toolInfoFromToolUse(chunk, supportsTerminalOutput, options?.cwd),
            };
          }
        }
        break;
      }

      case "tool_result":
      case "tool_search_tool_result":
      case "web_fetch_tool_result":
      case "web_search_tool_result":
      case "code_execution_tool_result":
      case "bash_code_execution_tool_result":
      case "text_editor_code_execution_tool_result":
      case "mcp_tool_result": {
        const toolUse = toolUseCache[chunk.tool_use_id];
        if (!toolUse) {
          logger.error(
            `[claude-agent-acp] Got a tool result for tool use that wasn't tracked: ${chunk.tool_use_id}`,
          );
          break;
        }

        if (
          toolUse.name === "TaskCreate" ||
          toolUse.name === "TaskUpdate" ||
          toolUse.name === "TaskList" ||
          toolUse.name === "TaskGet"
        ) {
          // Headless/SDK sessions emit Task* tools instead of TodoWrite.
          // TaskCreate / TaskUpdate mutate the accumulated task list; TaskList
          // and TaskGet are read-only so we just suppress their tool_call /
          // tool_result events. The plan update is emitted as a snapshot of
          // the accumulated state, mirroring the legacy TodoWrite behavior.
          const isError = "is_error" in chunk && chunk.is_error;
          if (!isError) {
            if (toolUse.name === "TaskCreate") {
              applyTaskCreate(
                taskState,
                toolUse.input as Parameters<typeof applyTaskCreate>[1],
                parseTaskCreateOutput(chunk.content),
              );
            } else if (toolUse.name === "TaskUpdate") {
              applyTaskUpdate(taskState, toolUse.input as Parameters<typeof applyTaskUpdate>[1]);
            }
          }
          if (!isError && (toolUse.name === "TaskCreate" || toolUse.name === "TaskUpdate")) {
            update = {
              sessionUpdate: "plan",
              entries: taskStateToPlanEntries(taskState),
            };
          }
        } else if (toolUse.name !== "TodoWrite") {
          const { _meta: toolMeta, ...toolUpdate } = toolUpdateFromToolResult(
            chunk,
            toolUseCache[chunk.tool_use_id],
            supportsTerminalOutput,
          );

          // When terminal output is supported, send terminal_output as a
          // separate notification to match codex-acp's streaming lifecycle:
          //   1. tool_call       → _meta.terminal_info  (already sent above)
          //   2. tool_call_update → _meta.terminal_output (sent here)
          //   3. tool_call_update → _meta.terminal_exit  (sent below with status)
          if (toolMeta?.terminal_output) {
            output.push({
              sessionId,
              update: {
                _meta: {
                  terminal_output: toolMeta.terminal_output,
                  ...(options?.parentToolUseId
                    ? {
                        claudeCode: {
                          parentToolUseId: options.parentToolUseId,
                          ...(options.subagentCache?.get(options.parentToolUseId)
                            ? {
                                subagentId: options.subagentCache.get(options.parentToolUseId)!
                                  .agentId,
                                subagentName: options.subagentCache.get(options.parentToolUseId)!
                                  .name,
                                ...(options.subagentCache.get(options.parentToolUseId)!.color !==
                                undefined
                                  ? {
                                      subagentColor: options.subagentCache.get(
                                        options.parentToolUseId,
                                      )!.color,
                                    }
                                  : {}),
                              }
                            : {}),
                        },
                      }
                    : {}),
                },
                toolCallId: chunk.tool_use_id,
                sessionUpdate: "tool_call_update" as const,
              },
            });
          }

          update = {
            _meta: {
              claudeCode: {
                toolName: toolUse.name,
              },
              ...(toolMeta?.terminal_exit ? { terminal_exit: toolMeta.terminal_exit } : {}),
            } satisfies ToolUpdateMeta,
            toolCallId: chunk.tool_use_id,
            sessionUpdate: "tool_call_update",
            status: "is_error" in chunk && chunk.is_error ? "failed" : "completed",
            rawOutput: chunk.content,
            ...toolUpdate,
          };

          // Signal to the queue owner that this session has scheduled future
          // activity so it can disable its idle TTL and keep the process tree
          // alive until the scheduled wakeup fires.
          const isSchedulingTool =
            toolUse.name === "ScheduleWakeup" ||
            toolUse.name === "CronCreate" ||
            toolUse.name === "RemoteTrigger";
          const isToolError = "is_error" in chunk && chunk.is_error;
          if (isSchedulingTool && !isToolError) {
            output.push({
              sessionId,
              update: {
                sessionUpdate: "tool_call_update" as const,
                toolCallId: chunk.tool_use_id,
                _meta: {
                  claudeCode: {
                    hasScheduledWakeup: true,
                  },
                },
              },
            });
          }
        }
        break;
      }

      case "document":
      case "search_result":
      case "redacted_thinking":
      case "input_json_delta":
      case "citations_delta":
      case "signature_delta":
      case "container_upload":
      case "compaction":
      case "compaction_delta":
      case "advisor_tool_result":
      case "mid_conv_system":
        break;

      default:
        unreachable(chunk, logger);
        break;
    }
    if (update) {
      if (options?.parentToolUseId) {
        const subagent = options.subagentCache?.get(options.parentToolUseId);
        update._meta = {
          ...update._meta,
          claudeCode: {
            ...(update._meta?.claudeCode || {}),
            parentToolUseId: options.parentToolUseId,
            ...(subagent
              ? {
                  subagentId: subagent.agentId,
                  subagentName: subagent.name,
                  ...(subagent.color !== undefined ? { subagentColor: subagent.color } : {}),
                }
              : {}),
          },
        };
      }
      if (options?.claudeUuid) {
        update._meta = {
          ...update._meta,
          claudeUuid: options.claudeUuid,
        };
      }
      output.push({ sessionId, update });
    }
  }

  return output;
}

export function streamEventToAcpNotifications(
  message: SDKPartialAssistantMessage,
  sessionId: string,
  toolUseCache: ToolUseCache,
  client: AgentSideConnection,
  logger: Logger,
  options?: {
    clientCapabilities?: ClientCapabilities;
    cwd?: string;
    taskState?: TaskState;
    subagentCache?: Map<string, SubagentInfo>;
  },
): SessionNotification[] {
  const event = message.event;
  switch (event.type) {
    case "content_block_start":
      return toAcpNotifications(
        [event.content_block],
        "assistant",
        sessionId,
        toolUseCache,
        client,
        logger,
        {
          clientCapabilities: options?.clientCapabilities,
          parentToolUseId: message.parent_tool_use_id,
          cwd: options?.cwd,
          taskState: options?.taskState,
          subagentCache: options?.subagentCache,
        },
      );
    case "content_block_delta":
      return toAcpNotifications(
        [event.delta],
        "assistant",
        sessionId,
        toolUseCache,
        client,
        logger,
        {
          clientCapabilities: options?.clientCapabilities,
          parentToolUseId: message.parent_tool_use_id,
          cwd: options?.cwd,
          taskState: options?.taskState,
          subagentCache: options?.subagentCache,
        },
      );
    // No content. `ping` is a Messages-API keep-alive event that the SDK's
    // `BetaRawMessageStreamEvent` union doesn't include even though the
    // wire format emits it; the `as never` cast lets us no-op it here
    // instead of letting it fall through to `unreachable`.
    case "ping" as never:
    case "message_start":
    case "message_delta":
    case "message_stop":
    case "content_block_stop":
      return [];

    default:
      unreachable(event, logger);
      return [];
  }
}

export function runAcp() {
  const input = nodeToWebWritable(process.stdout);
  const output = nodeToWebReadable(process.stdin);

  const stream = ndJsonStream(input, output);
  let agent!: ClaudeAcpAgent;
  const connection = new AgentSideConnection((client) => {
    agent = new ClaudeAcpAgent(client);
    return agent;
  }, stream);
  return { connection, agent };
}

function commonPrefixLength(a: string, b: string) {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) {
    i++;
  }
  return i;
}

/** Best-effort first guess of a model's context window, used only until a
 *  `result` message arrives with the authoritative `modelUsage.contextWindow`.
 *
 *  Two pre-result signals, checked in order:
 *  1. A `1m` token in the model ID — Anthropic's explicit 1M-context variants
 *     and the `opus[1m]`/`sonnet[1m]` display aliases encode "1m" as a distinct
 *     token (e.g. "claude-opus-4-6-1m"); `\b1m\b` catches it without also
 *     matching "10m" or an embedded substring.
 *  2. "1M context" in the model's `description`. This is the ONLY pre-result
 *     signal that separates the box-default `default` model (the current Opus
 *     *with 1M context* → 1,000,000) from plain `opus` (base Opus → 200,000):
 *     both resolve to the same base API model id (`claude-opus-5` on CC 2.1.219,
 *     `claude-opus-4-8` before it), so the ID alone cannot tell them apart. The
 *     model menu's own description carries the distinction — the `default`
 *     ModelInfo reads "Opus 5 with 1M context", while our injected `opus` row
 *     reads just "Opus" (no "1M context" phrase) and stays at the default.
 *     `description` is the SDK `ModelInfo.description` ("Description of the
 *     model's capabilities"); there is no structured context-window field. */
export function inferContextWindowFromModel(model: string, description?: string): number | null {
  if (/\b1m\b/i.test(model)) return 1_000_000;
  // Fable is a 1M-context model in EVERY form the adapter sees it: the injected
  // `fable` alias AND the concrete `claude-fable-5` the bundled binary resolves
  // it to (CC ≥2.1.172, which now natively surfaces `claude-fable-5`). The
  // concrete id carries no `\b1m\b` token, and its SDK-native ModelInfo reads
  // "Fable 5 · Most capable…" — no "1M context" phrase — so neither the id nor
  // the description branch below matches it. Recognise the family by id here so
  // the pre-result mid-stream path works: `message_start` reports the concrete
  // `claude-fable-5` with NO description, so without this every Fable turn
  // advertises the 200k default until the end-of-turn `result` corrects it — the
  // agent perceives a 200k window and compacts early, and any emitted 200k
  // poisons the persisted `contextWindowSizeHint` that a resume round-trips.
  // (brick ef7be3f5 — regression after the CC upgrade surfaced `claude-fable-5`;
  // the prior fix a1762e24 only tagged the `fable` ALIAS description.)
  if (/\bfable\b/i.test(model)) return 1_000_000;
  if (description && /\b1m\b[\s_-]*context/i.test(description)) return 1_000_000;
  return null;
}

function parseModelConfig(
  raw: string | undefined,
): { modelOverrides?: Record<string, string>; availableModels?: string[] } | undefined {
  if (!raw) return undefined;
  const parsed = JSON.parse(raw);
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new Error("CLAUDE_MODEL_CONFIG must be a JSON object");
  }
  const result: { modelOverrides?: Record<string, string>; availableModels?: string[] } = {};
  if (parsed.modelOverrides !== undefined) result.modelOverrides = parsed.modelOverrides;
  if (parsed.availableModels !== undefined) result.availableModels = parsed.availableModels;
  return Object.keys(result).length > 0 ? result : undefined;
}

function getMatchingModelUsage(modelUsage: Record<string, ModelUsage>, currentModel: string) {
  let bestKey: string | null = null;
  let bestLen = 0;

  for (const key of Object.keys(modelUsage)) {
    const len = commonPrefixLength(key, currentModel);
    if (len > bestLen) {
      bestLen = len;
      bestKey = key;
    }
  }

  if (bestKey) {
    return modelUsage[bestKey];
  }
}
