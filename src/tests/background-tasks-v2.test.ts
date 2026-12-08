// `_claude/backgroundTasks` v2 and `_claude/sessionState` — brick cb4ff31b Phase 3,
// CONCEPTION §13.3 (frozen contract). Seeds T1–T17; T18 was answered against a real CLI
// (evidence/phase3-adapter/t18-real-cli-sleep5.log in that brick). Every row here fails if the
// guarantee it names breaks; the negative rows pin what must NOT be sent.

import { afterEach, beforeEach, describe, it, expect, vi } from "vitest";
import { randomUUID } from "crypto";
import { query as sdkQuery } from "@anthropic-ai/claude-agent-sdk";
import {
  BACKGROUND_TASK_LAST_LINE_ENABLED,
  BACKGROUND_TASKS_NOTIFICATION,
  BACKGROUND_TASKS_PARAMS_MAX_BYTES,
  ClaudeAcpAgent,
  SESSION_STATE_NOTIFICATION,
  capBackgroundTasksParams,
  lastOutputLine,
} from "../acp-agent.js";

type Wire = { k: "update"; n: any } | { k: "ext"; method: string; params: any; t: number };

const S = 1000;
const MIN = 60 * S;

function manualQuery(getTaskOutput?: (id: string) => Promise<unknown>) {
  const queue: any[] = [];
  const waiters: Array<(r: { value: any; done: boolean }) => void> = [];
  const query: any = {
    next() {
      if (queue.length) return Promise.resolve({ value: queue.shift(), done: false });
      return new Promise((res) => waiters.push(res));
    },
    interrupt: vi.fn(async () => {}),
    close: vi.fn(),
    [Symbol.asyncIterator]() {
      return this;
    },
  };
  if (getTaskOutput) query.getTaskOutput = vi.fn(getTaskOutput);
  return {
    query,
    push(msg: any) {
      const w = waiters.shift();
      if (w) w({ value: msg, done: false });
      else queue.push(msg);
    },
  };
}

function setup(
  opts: { getTaskOutput?: (id: string) => Promise<unknown>; lastLine?: boolean } = {},
) {
  const wire: Wire[] = [];
  const logs: string[] = [];
  const logger = { log: (...a: any[]) => logs.push(a.join(" ")), error: () => {} };
  const client = {
    failExt: undefined as undefined | ((method: string) => boolean),
    async sessionUpdate(n: any) {
      wire.push({ k: "update", n });
    },
    async extNotification(method: string, params: any) {
      if (client.failExt?.(method)) throw new Error("transport hiccup");
      wire.push({ k: "ext", method, params: JSON.parse(JSON.stringify(params)), t: Date.now() });
    },
  };
  const mq = manualQuery(opts.getTaskOutput);
  const pushed: any[] = [];
  const agent = new ClaudeAcpAgent(client as any, logger);
  if (opts.lastLine !== undefined) agent.backgroundTaskLastLine = opts.lastLine;
  agent.sessions["s"] = {
    query: mq.query,
    input: { push: (m: any) => pushed.push(m), end: vi.fn() },
    cancelled: false,
    cwd: "/test",
    sessionFingerprint: JSON.stringify({ cwd: "/test", mcpServers: [] }),
    modes: { currentModeId: "default", availableModes: [] },
    models: { currentModelId: "default", availableModels: [] },
    modelInfos: [],
    settingsManager: { dispose: vi.fn() },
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
  } as any;
  (agent as any).startBackgroundReaderLoop("s");
  return { agent, wire, logs, pushed, client, query: mq.query, push: mq.push };
}

/** Let the reader loop's promise chain run (fake timers do not advance microtasks by themselves). */
async function settle() {
  for (let i = 0; i < 50; i++) await Promise.resolve();
}

async function feed(t: ReturnType<typeof setup>, msgs: any[]) {
  for (const m of msgs) {
    t.push(m);
    await settle();
  }
}

const sys = (subtype: string, extra: Record<string, unknown> = {}) => ({
  type: "system",
  subtype,
  session_id: "s",
  uuid: randomUUID(),
  ...extra,
});
const changed = (tasks: Array<Record<string, unknown>>) =>
  sys("background_tasks_changed", { tasks });
const task = (id: string, type = "local_bash", description = "task " + id, extra = {}) => ({
  task_id: id,
  task_type: type,
  description,
  ...extra,
});
const toolUse = (id: string, name: string, input: Record<string, unknown>) => ({
  type: "tool_use",
  id,
  name,
  input,
});
const toolResult = (toolUseId: string, result: Record<string, unknown>) => ({
  type: "user",
  session_id: "s",
  parent_tool_use_id: null,
  uuid: randomUUID(),
  message: {
    role: "user",
    content: [{ type: "tool_result", tool_use_id: toolUseId, content: "ok" }],
  },
  tool_use_result: result,
});

const bg = (wire: Wire[]) =>
  wire.flatMap((w) =>
    w.k === "ext" && w.method === BACKGROUND_TASKS_NOTIFICATION ? [{ ...w.params, _t: w.t }] : [],
  );
const states = (wire: Wire[]) =>
  wire.flatMap((w) => (w.k === "ext" && w.method === SESSION_STATE_NOTIFICATION ? [w.params] : []));
const lastOf = <T>(xs: T[]): T => xs[xs.length - 1];
/** A recorded payload without the test's own receive-time stamp. */
const wireParams = (p: any) => {
  const copy = { ...p };
  delete copy._t;
  return copy;
};
const OUTPUT_FIELDS = ["outputBytes", "outputChangedAt", "lastLine", "lastLineBytes"];

/** Start a background task: the launching tool_use is cached, task_started names the tool, then the
 *  set joins — one membership payload, already carrying the tool name. (The SDK may also send the
 *  set first; then the name arrives in a second payload — pinned in background-tasks.test.ts.) */
async function launch(
  t: ReturnType<typeof setup>,
  id: string,
  tool: string,
  input: Record<string, unknown>,
  setTasks: Array<Record<string, unknown>>,
) {
  (t.agent as any).toolUseCache["toolu_" + id] = toolUse("toolu_" + id, tool, input);
  await feed(t, [
    sys("task_started", { task_id: id, tool_use_id: "toolu_" + id, description: "d" }),
    changed(setTasks),
  ]);
}

const outputOf = (text: string) => ({
  output: text,
  total_bytes: Buffer.byteLength(text),
  truncated: false,
});

beforeEach(() => {
  vi.useFakeTimers({ now: new Date("2026-12-08T20:00:00.000Z") });
});
afterEach(() => {
  vi.useRealTimers();
});

describe("lastLine extraction (T1, T2)", () => {
  it("T1: ANSI stripped, last non-empty line, bytes of that line", () => {
    expect(lastOutputLine("\u001b[32mok\u001b[0m\nrun 87/100 passed\n\n")).toEqual({
      lastLine: "run 87/100 passed",
      lastLineBytes: 17,
    });
  });

  it("T1: OSC removed, controls → space, tab kept, CRLF lines, a line of only escapes is empty", () => {
    expect(lastOutputLine("a\r\n\u001b]0;title\u0007step\u0001one\tdone\r\n\u001b[2K\r\n")).toEqual(
      {
        lastLine: "step one\tdone",
        lastLineBytes: 13,
      },
    );
    expect(lastOutputLine("")).toBeUndefined();
    expect(lastOutputLine("\n  \n\u001b[0m\n")).toBeUndefined();
  });

  it("T2: a 400-char line is cut to 160 units ending in …; lastLineBytes is the full 400", () => {
    const r = lastOutputLine("x".repeat(400) + "\n")!;
    expect(r.lastLine).toHaveLength(160);
    expect(r.lastLine.endsWith("…")).toBe(true);
    expect(r.lastLineBytes).toBe(400);
  });

  it("T2: the cut never splits a surrogate pair", () => {
    const r = lastOutputLine("a".repeat(158) + "😀".repeat(10))!;
    expect(r.lastLine.length).toBeLessThanOrEqual(160);
    expect(r.lastLine).toBe("a".repeat(158) + "…");
  });
});

describe("output polling and fail-soft (T3, T4, T17)", () => {
  it("T3: a query without getTaskOutput — no output fields, v1 payloads plus keepaliveMs, nothing thrown", async () => {
    const t = setup({ lastLine: true });
    expect("getTaskOutput" in t.query).toBe(false);
    await launch(t, "b1", "Bash", { command: "make", run_in_background: true }, [
      task("b1", "local_bash", "make"),
    ]);
    await vi.advanceTimersByTimeAsync(11 * MIN);
    const sent = bg(t.wire);
    expect(sent.length).toBeGreaterThanOrEqual(1);
    for (const p of sent) {
      for (const tk of p.tasks) for (const f of OUTPUT_FIELDS) expect(tk).not.toHaveProperty(f);
    }
    // Byte-identical to the v1 payload apart from keepaliveMs.
    const first = sent[0];
    const { keepaliveMs, ...v1 } = wireParams(first);
    expect(keepaliveMs).toBe(300000);
    expect(JSON.stringify(v1)).toBe(
      JSON.stringify({
        sessionId: "s",
        at: first.at,
        tasks: [
          {
            taskId: "b1",
            taskType: "local_bash",
            description: "make",
            startedAt: first.at,
            toolName: "Bash",
          },
        ],
      }),
    );
    expect(t.logs.filter((l) => l.includes("no getTaskOutput")).length).toBeLessThanOrEqual(1);
  });

  it("T4: getTaskOutput hangs 10 s — a membership change is still sent within 100 ms; after 3 failures that task is not polled again", async () => {
    const hang = () => new Promise((res) => setTimeout(() => res(outputOf("late")), 10 * S));
    const t = setup({ getTaskOutput: hang });
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    // The first tick's poll is now hanging (started at 30 s).
    await vi.advanceTimersByTimeAsync(31 * S);
    expect(t.query.getTaskOutput).toHaveBeenCalledTimes(1);
    const before = bg(t.wire).length;
    t.push(changed([task("b1"), task("b2")]));
    await vi.advanceTimersByTimeAsync(100);
    const sent = bg(t.wire);
    expect(sent.length).toBe(before + 1);
    expect(lastOf(sent).tasks.map((x: any) => x.taskId)).toEqual(["b1", "b2"]);
    await vi.advanceTimersByTimeAsync(10 * MIN);
    const callsFor = (id: string) =>
      t.query.getTaskOutput.mock.calls.filter((c: any[]) => c[0] === id).length;
    expect(callsFor("b1")).toBe(3);
    expect(callsFor("b2")).toBe(3);
    expect(t.logs.filter((l) => l.includes("no longer polled"))).toHaveLength(2);
    for (const p of bg(t.wire))
      for (const tk of p.tasks) expect(tk).not.toHaveProperty("outputBytes");
  });

  it("T4: rejections and invalid shapes count as failures; a success in between resets the count", async () => {
    const answers: Array<() => Promise<unknown>> = [
      () => Promise.reject(new Error("refused")),
      () => Promise.resolve({ output: 5, total_bytes: 1, truncated: false }),
      () => Promise.resolve(outputOf("ok\n")), // resets
      () => Promise.resolve({ output: "x", total_bytes: -1, truncated: false }),
      () => Promise.resolve({ output: "x", total_bytes: 1.5, truncated: false }),
      () => {
        throw new Error("sync throw");
      },
      () => Promise.resolve(outputOf("never asked")),
    ];
    let i = 0;
    const t = setup({ getTaskOutput: () => answers[i++]() });
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    await vi.advanceTimersByTimeAsync(20 * MIN);
    expect(t.query.getTaskOutput).toHaveBeenCalledTimes(6);
    // The output fields were sent while known, and are omitted once polling gave up.
    const last = lastOf(bg(t.wire));
    expect(last.tasks[0]).not.toHaveProperty("outputBytes");
  });

  it("polls only local_bash tasks, and stops polling once the set is empty", async () => {
    const t = setup({ getTaskOutput: async () => outputOf("hi\n") });
    await feed(t, [changed([task("a1", "local_agent"), task("b1", "local_bash")])]);
    await vi.advanceTimersByTimeAsync(2 * MIN);
    const ids = t.query.getTaskOutput.mock.calls.map((c: any[]) => c[0]);
    expect(ids.length).toBeGreaterThan(0);
    expect(new Set(ids)).toEqual(new Set(["b1"]));
    await feed(t, [changed([])]);
    const n = t.query.getTaskOutput.mock.calls.length;
    const sentN = bg(t.wire).length;
    await vi.advanceTimersByTimeAsync(20 * MIN);
    expect(t.query.getTaskOutput.mock.calls.length).toBe(n);
    expect(bg(t.wire).length).toBe(sentN); // after the empty send, nothing more
  });

  it("outputBytes / outputChangedAt: changedAt is the poll time bytes first took their current value", async () => {
    let text = "a\n";
    const t = setup({ getTaskOutput: async () => outputOf(text) });
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    await vi.advanceTimersByTimeAsync(30 * S); // poll 1 at +30 s
    const firstSeen = new Date(Date.now()).toISOString();
    await vi.advanceTimersByTimeAsync(4 * MIN + 30 * S); // keepalive at +300 s
    let p = lastOf(bg(t.wire));
    expect(p.tasks[0].outputBytes).toBe(2);
    expect(p.tasks[0].outputChangedAt).toBe(firstSeen);
    text = "a\nbb\n";
    await vi.advanceTimersByTimeAsync(30 * S); // +330 s: poll sees growth
    const grewAt = new Date(Date.now()).toISOString();
    await vi.advanceTimersByTimeAsync(5 * MIN); // next keepalive
    p = lastOf(bg(t.wire));
    expect(p.tasks[0].outputBytes).toBe(5);
    expect(p.tasks[0].outputChangedAt).toBe(grewAt);
  });

  it("T17 canary: the pinned SDK's query object has getTaskOutput (an SDK bump that drops it fails here)", () => {
    vi.useRealTimers();
    async function* none() {}
    const q = sdkQuery({
      prompt: none(),
      options: { pathToClaudeCodeExecutable: "/nonexistent/claude" },
    });
    try {
      expect(typeof (q as unknown as { getTaskOutput?: unknown }).getTaskOutput).toBe("function");
    } finally {
      q.close();
    }
  });
});

describe("cadence (T5, T6, T14, T15)", () => {
  it("T5: output growing every second for 10 min ⇒ ≤ 5 refreshes, ≥ 120 s apart, plus the membership send", async () => {
    const t0 = Date.now();
    const t = setup({
      lastLine: true,
      getTaskOutput: async () => {
        const n = Math.floor((Date.now() - t0) / S);
        return outputOf(`line ${n}\n`.repeat(1) + "x".repeat(n));
      },
    });
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    const membership = bg(t.wire).length;
    expect(membership).toBe(1);
    await vi.advanceTimersByTimeAsync(10 * MIN);
    const refreshes = bg(t.wire).slice(membership);
    expect(refreshes.length).toBeGreaterThanOrEqual(4); // it does refresh on change …
    expect(refreshes.length).toBeLessThanOrEqual(5); // … at most one per 120 s
    const times = bg(t.wire).map((p) => p._t);
    for (let i = 1; i < times.length; i++)
      expect(times[i] - times[i - 1]).toBeGreaterThanOrEqual(120 * S);
    expect(lastOf(refreshes).tasks[0].lastLine).toMatch(/^x+…?$/);
  });

  it("gate default is ON (release bgw-cb4ff31b): a default agent sends lastLine and refreshes on change", async () => {
    expect(BACKGROUND_TASK_LAST_LINE_ENABLED).toBe(true);
    const t0 = Date.now();
    const t = setup({
      getTaskOutput: async () => outputOf("tick " + Math.floor((Date.now() - t0) / S) + "\n"),
    });
    expect(t.agent.backgroundTaskLastLine).toBe(true);
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    await vi.advanceTimersByTimeAsync(10 * MIN);
    const sent = bg(t.wire);
    expect(sent.length).toBeGreaterThan(3); // more than membership + two keepalives: refreshes
    expect(lastOf(sent).tasks[0].lastLine).toMatch(/^tick \d+$/);
    expect(lastOf(sent).tasks[0].lastLineBytes).toBe(lastOf(sent).tasks[0].lastLine.length);
  });

  it("gate OFF (per-instance override): no lastLine ever, and growing output refreshes only at the 5-min keepalive", async () => {
    const t0 = Date.now();
    const t = setup({
      lastLine: false,
      getTaskOutput: async () => outputOf("tick " + Math.floor((Date.now() - t0) / S) + "\n"),
    });
    expect(t.agent.backgroundTaskLastLine).toBe(false);
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    await vi.advanceTimersByTimeAsync(10 * MIN);
    const sent = bg(t.wire);
    expect(sent).toHaveLength(3); // membership + keepalives at 5 and 10 min
    expect(sent[1]._t - sent[0]._t).toBe(5 * MIN);
    for (const p of sent)
      for (const tk of p.tasks) {
        expect(tk).not.toHaveProperty("lastLine");
        expect(tk).not.toHaveProperty("lastLineBytes");
      }
    expect(sent[2].tasks[0].outputBytes).toBeGreaterThan(0); // the ungated fields still flow
  });

  it("T6: a set unchanged for 11 min ⇒ 2 keepalives with fresh at and identical tasks; an empty set ⇒ none", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true, timeout: 600000 }, [task("b1")]);
    await vi.advanceTimersByTimeAsync(11 * MIN);
    const sent = bg(t.wire);
    expect(sent).toHaveLength(3);
    expect(new Set(sent.map((p) => p.at)).size).toBe(3);
    expect(sent[1].tasks).toEqual(sent[0].tasks);
    expect(sent[2].tasks).toEqual(sent[0].tasks);
    expect(sent.every((p) => p.keepaliveMs === 300000)).toBe(true);

    const e = setup();
    await feed(e, [changed([])]);
    await vi.advanceTimersByTimeAsync(11 * MIN);
    expect(bg(e.wire)).toHaveLength(1);
    expect(e.agent.sessions["s"].backgroundTasks!.timer).toBeUndefined();
  });

  it("T14: a keepalive whose send fails is re-sent at the next event (and retried by the next tick)", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    expect(bg(t.wire)).toHaveLength(1);
    t.client.failExt = (m) => m === BACKGROUND_TASKS_NOTIFICATION;
    await vi.advanceTimersByTimeAsync(5 * MIN); // keepalive attempt fails
    expect(bg(t.wire)).toHaveLength(1);
    t.client.failExt = undefined;
    // Same membership: before v2 this was deduplicated; after a failed send it must go out.
    await feed(t, [changed([task("b1")])]);
    expect(bg(t.wire)).toHaveLength(2);

    const r = setup();
    await launch(r, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    r.client.failExt = (m) => m === BACKGROUND_TASKS_NOTIFICATION;
    await vi.advanceTimersByTimeAsync(5 * MIN);
    r.client.failExt = undefined;
    await vi.advanceTimersByTimeAsync(30 * S); // no event at all: the next tick retries
    expect(bg(r.wire)).toHaveLength(2);
  });

  it("T15: session close clears every poll and keepalive timer", async () => {
    const t = setup({ getTaskOutput: async () => outputOf("x\n") });
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    const tracker = t.agent.sessions["s"].backgroundTasks!;
    expect(tracker.timer).toBeDefined();
    const sends = bg(t.wire).length;
    await t.agent.closeSession({ sessionId: "s" } as any);
    expect(tracker.timer).toBeUndefined();
    await vi.advanceTimersByTimeAsync(20 * MIN);
    expect(t.query.getTaskOutput).not.toHaveBeenCalled();
    expect(bg(t.wire).length).toBe(sends);
    expect(vi.getTimerCount()).toBe(0); // nothing left armed: an interval would still count
  });

  it("T15: process exit (dispose) clears them too, for every session", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    const tracker = t.agent.sessions["s"].backgroundTasks!;
    expect(tracker.timer).toBeDefined();
    await t.agent.dispose();
    expect(tracker.timer).toBeUndefined();
    await vi.advanceTimersByTimeAsync(20 * MIN);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("T15: a tracker whose session was replaced stops its own timer at the next tick", async () => {
    const t = setup({ getTaskOutput: async () => outputOf("x\n") });
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    const tracker = t.agent.sessions["s"].backgroundTasks!;
    delete t.agent.sessions["s"];
    await vi.advanceTimersByTimeAsync(30 * S);
    expect(tracker.timer).toBeUndefined();
    expect(t.query.getTaskOutput).not.toHaveBeenCalled();
  });
});

describe("payload cap (T7) and description cap", () => {
  it("T7: 20 tasks, 500-char descriptions and lines ⇒ ≤ 6144 bytes; lines dropped before descriptions are squeezed", async () => {
    const t = setup({
      lastLine: true,
      getTaskOutput: async () => outputOf("L".repeat(500) + "\n"),
    });
    const tasks = Array.from({ length: 20 }, (_, i) =>
      task("b" + i, "local_bash", "d".repeat(500)),
    );
    await feed(t, [changed(tasks)]);
    await vi.advanceTimersByTimeAsync(5 * MIN);
    const last = lastOf(bg(t.wire));
    const params = wireParams(last);
    expect(Buffer.byteLength(JSON.stringify(params))).toBeLessThanOrEqual(
      BACKGROUND_TASKS_PARAMS_MAX_BYTES,
    );
    expect(params.tasks).toHaveLength(20);
    expect(params.tasks.filter((x: any) => x.lastLine !== undefined)).toHaveLength(0);
    expect(params.tasks.every((x: any) => x.description.length === 80)).toBe(true);
  });

  it("T7: lastLine only on the 3 most recently started pollable tasks", async () => {
    const t = setup({
      lastLine: true,
      getTaskOutput: async (id) => outputOf("out of " + id + "\n"),
    });
    await feed(t, [changed([task("b0")])]);
    await vi.advanceTimersByTimeAsync(1 * S);
    await feed(t, [changed([task("b0"), task("b1"), task("a1", "local_agent")])]);
    await vi.advanceTimersByTimeAsync(1 * S);
    await feed(t, [
      changed([task("b0"), task("b1"), task("a1", "local_agent"), task("b2"), task("b3")]),
    ]);
    await vi.advanceTimersByTimeAsync(5 * MIN);
    const last = lastOf(bg(t.wire));
    const withLine = last.tasks
      .filter((x: any) => x.lastLine !== undefined)
      .map((x: any) => x.taskId);
    expect(withLine.sort()).toEqual(["b1", "b2", "b3"]);
    expect(last.tasks.find((x: any) => x.taskId === "b0").outputBytes).toBeGreaterThan(0);
    expect(last.tasks.find((x: any) => x.taskId === "b3").lastLine).toBe("out of b3");
  });

  it("cap order: dropping the oldest line is enough ⇒ only that line goes, descriptions untouched", () => {
    const mk = (id: string, startedAt: string, desc: number) => ({
      taskId: id,
      taskType: "local_bash",
      description: "d".repeat(desc),
      startedAt,
      outputBytes: 1,
      outputChangedAt: startedAt,
      lastLine: "l".repeat(160),
      lastLineBytes: 160,
    });
    const build = (desc: number) => ({
      sessionId: "s",
      at: "2026-12-08T20:00:00.000Z",
      keepaliveMs: 300000,
      tasks: [
        mk("new", "2026-12-08T20:00:02.000Z", desc),
        mk("old", "2026-12-08T20:00:00.000Z", desc),
        mk("mid", "2026-12-08T20:00:01.000Z", desc),
      ],
    });
    // Size the descriptions so the params are 60 bytes over the cap: one dropped line fits it.
    const desc = Math.floor((6144 + 60 - Buffer.byteLength(JSON.stringify(build(0)))) / 3);
    const params = build(desc);
    const before = Buffer.byteLength(JSON.stringify(params));
    expect(before).toBeGreaterThan(6144);
    expect(before).toBeLessThanOrEqual(6144 + 62);
    capBackgroundTasksParams(params);
    expect(params.tasks.map((x) => x.lastLine !== undefined)).toEqual([true, false, true]);
    expect(params.tasks.every((x) => x.description.length === desc)).toBe(true);
  });

  it("never drops a task: 40 tasks over the cap ⇒ all 40 sent, descriptions cut to 32 (§13.5 item 1)", () => {
    const logs: string[] = [];
    const params = {
      sessionId: "s",
      at: "2026-12-08T20:00:00.000Z",
      tasks: Array.from({ length: 40 }, (_, i) => ({
        taskId: "t" + i,
        taskType: "local_bash",
        description: "d".repeat(150),
        startedAt: "2026-12-08T20:00:00.000Z",
      })),
    };
    capBackgroundTasksParams(params, { log: (m: string) => logs.push(m), error: () => {} });
    expect(params.tasks).toHaveLength(40);
    expect(params.tasks.map((t) => t.taskId)).toEqual(
      Array.from({ length: 40 }, (_, i) => "t" + i),
    );
    expect(params.tasks.every((t) => t.description.length === 32)).toBe(true);
  });

  // CONCEPTION §13.5 item 1 (HoD 2026-12-08): the last step cuts descriptions to 32 units; a task is
  // never dropped; still over ⇒ sent anyway, one log line per process.
  const fullTask = (i: number, desc: string, parent: boolean) => ({
    taskId: "b" + String(i).padStart(8, "0"),
    taskType: "local_bash",
    description: desc,
    startedAt: "2026-12-08T20:41:33.422Z",
    toolName: "Monitor",
    timeoutMs: 1800000,
    ...(parent && { parentTaskId: "a84d00453e28e1640" }),
    outputBytes: 123456789,
    outputChangedAt: "2026-12-08T20:41:33.422Z",
    lastLine: "漢".repeat(160),
    lastLineBytes: 480,
  });
  const header = {
    sessionId: "5dddb8b9-d8c4-4f05-a23a-a166765adf26",
    at: "2026-12-08T20:41:33.422Z",
    keepaliveMs: 300000,
  };

  it("32-unit step: 20 tasks with CJK descriptions and ordinary fields ⇒ descriptions cut to 32, every task kept, fits", () => {
    const params = {
      ...header,
      tasks: Array.from({ length: 20 }, (_, i) => ({
        taskId: "b" + String(i).padStart(8, "0"),
        taskType: "local_bash",
        description: "漢".repeat(200),
        startedAt: "2026-12-08T20:41:33.422Z",
        toolName: "Bash",
        timeoutMs: 600000,
      })),
    };
    const logs: string[] = [];
    capBackgroundTasksParams(params, { log: (m: string) => logs.push(m), error: () => {} });
    expect(params.tasks).toHaveLength(20);
    expect(params.tasks.every((t) => t.description === "漢".repeat(31) + "…")).toBe(true);
    expect(Buffer.byteLength(JSON.stringify(params))).toBeLessThanOrEqual(
      BACKGROUND_TASKS_PARAMS_MAX_BYTES,
    );
    expect(logs).toHaveLength(0);
  });

  it("worst case (20 tasks, CJK, every field set) is STILL over after the 32-unit step: sent with every task, one log line per process", () => {
    // Measured: 6295 bytes without parentTaskId, 6995 with it — the cap cannot hold here without
    // dropping a task, which membership forbids.
    const logs: string[] = [];
    const logger = { log: (m: string) => logs.push(m), error: () => {} };
    const params = {
      ...header,
      tasks: Array.from({ length: 20 }, (_, i) => fullTask(i, "漢".repeat(500), true)),
    };
    capBackgroundTasksParams(params, logger);
    expect(params.tasks).toHaveLength(20);
    expect(params.tasks.map((t) => t.taskId)).toEqual(
      Array.from({ length: 20 }, (_, i) => "b" + String(i).padStart(8, "0")),
    );
    expect(params.tasks.every((t) => t.description.length === 32 && t.lastLine === undefined)).toBe(
      true,
    );
    const bytes = Buffer.byteLength(JSON.stringify(params));
    expect(bytes).toBeGreaterThan(BACKGROUND_TASKS_PARAMS_MAX_BYTES);
    expect(bytes).toBeLessThan(7200);
    expect(logs).toHaveLength(1);
    expect(logs[0]).toContain("sent anyway");
    // A second over-cap payload in the same process logs nothing more.
    capBackgroundTasksParams(
      {
        ...header,
        tasks: Array.from({ length: 20 }, (_, i) => fullTask(i, "漢".repeat(500), true)),
      },
      logger,
    );
    expect(logs).toHaveLength(1);
  });

  it("a payload that fits is not touched (no description squeeze, no task dropped)", () => {
    const params = {
      sessionId: "s",
      at: "x",
      tasks: [
        { taskId: "t", taskType: "local_bash", description: "d".repeat(150), startedAt: "x" },
      ],
    };
    capBackgroundTasksParams(params);
    expect(params.tasks[0].description).toHaveLength(150);
  });

  it("a malformed entry (no description) passes through as in v1 and never throws", async () => {
    const t = setup();
    await feed(t, [changed([{ task_id: "a1", task_type: "local_agent" }])]);
    expect(bg(t.wire)[0].tasks).toEqual([
      { taskId: "a1", taskType: "local_agent", startedAt: bg(t.wire)[0].at },
    ]);
  });

  it("descriptions are capped at 200 units with … even when the payload fits", async () => {
    const t = setup();
    await feed(t, [changed([task("a1", "local_agent", "q".repeat(500))])]);
    const d = bg(t.wire)[0].tasks[0].description;
    expect(d).toHaveLength(200);
    expect(d.endsWith("…")).toBe(true);
  });
});

describe("timeoutMs / persistent / parentTaskId (T8–T13)", () => {
  const only = (t: ReturnType<typeof setup>) => lastOf(bg(t.wire)).tasks[0];

  it("T8: Bash run_in_background:true, timeout:600000 ⇒ timeoutMs:600000", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true, timeout: 600000 }, [task("b1")]);
    expect(only(t).timeoutMs).toBe(600000);
  });

  it("T8: a timeout above 2 h is clamped to 7,200,000; a non-positive one is unknown", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true, timeout: 9_000_000 }, [task("b1")]);
    expect(only(t).timeoutMs).toBe(7_200_000);
    const z = setup();
    await launch(z, "b1", "Bash", { run_in_background: true, timeout: 0 }, [task("b1")]);
    expect(only(z)).not.toHaveProperty("timeoutMs");
  });

  it("T9: Bash in the background without timeout ⇒ no timeoutMs", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true }, [task("b1")]);
    expect(only(t).toolName).toBe("Bash");
    expect(only(t)).not.toHaveProperty("timeoutMs");
  });

  it("T10: Bash auto-backgrounded (timedOutAfterMs) or by Ctrl+B ⇒ no timeoutMs, even with a foreground timeout", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { command: "make", timeout: 600000 }, [task("b1")]);
    await feed(t, [
      toolResult("toolu_b1", { stdout: "", backgroundTaskId: "b1", timedOutAfterMs: 600000 }),
    ]);
    expect(only(t)).not.toHaveProperty("timeoutMs");
    const u = setup();
    await launch(u, "b1", "Bash", { command: "make", timeout: 300000, run_in_background: false }, [
      task("b1"),
    ]);
    await feed(u, [
      toolResult("toolu_b1", { stdout: "", backgroundTaskId: "b1", backgroundedByUser: true }),
    ]);
    expect(only(u)).not.toHaveProperty("timeoutMs");
  });

  it("T11: Monitor timeout_ms:3600000 ⇒ timeoutMs:1800000", async () => {
    const t = setup();
    await launch(t, "m1", "Monitor", { timeout_ms: 3600000, command: "tail -f x" }, [task("m1")]);
    expect(only(t).toolName).toBe("Monitor");
    expect(only(t).timeoutMs).toBe(1800000);
  });

  it("T11: Monitor's tool result timeoutMs wins over its input, and is re-sent at once", async () => {
    const t = setup();
    await launch(t, "m1", "Monitor", { timeout_ms: 600000 }, [task("m1")]);
    expect(only(t).timeoutMs).toBe(600000);
    await feed(t, [toolResult("toolu_m1", { taskId: "m1", timeoutMs: 120000 })]);
    expect(only(t).timeoutMs).toBe(120000);
  });

  it("T12: Monitor result persistent:true ⇒ persistent:true, no timeoutMs; timeoutMs:0 likewise", async () => {
    const t = setup();
    await launch(t, "m1", "Monitor", { timeout_ms: 300000 }, [task("m1")]);
    await feed(t, [toolResult("toolu_m1", { taskId: "m1", timeoutMs: 0, persistent: true })]);
    expect(only(t).persistent).toBe(true);
    expect(only(t)).not.toHaveProperty("timeoutMs");
    const z = setup();
    await launch(z, "m1", "Monitor", { timeout_ms: 300000 }, [task("m1")]);
    await feed(z, [toolResult("toolu_m1", { taskId: "m1", timeoutMs: 0 })]);
    expect(only(z).persistent).toBe(true);
  });

  it("T12: a Monitor-shaped result for a Bash task is ignored (no persistent on a Bash task)", async () => {
    const t = setup();
    await launch(t, "b1", "Bash", { run_in_background: true, timeout: 60000 }, [task("b1")]);
    await feed(t, [toolResult("toolu_b1", { taskId: "b1", timeoutMs: 0, persistent: true })]);
    expect(only(t)).not.toHaveProperty("persistent");
    expect(only(t).timeoutMs).toBe(60000);
  });

  it("T13: the SDK's parent_task_id passes through as parentTaskId; absent stays absent", async () => {
    const t = setup();
    await feed(t, [changed([task("b1", "local_bash", "d", { parent_task_id: "a7" }), task("b2")])]);
    const tasks = lastOf(bg(t.wire)).tasks;
    expect(tasks[0].parentTaskId).toBe("a7");
    expect(tasks[1]).not.toHaveProperty("parentTaskId");
  });
});

describe("_claude/sessionState (T16)", () => {
  const replayOf = (t: ReturnType<typeof setup>) => ({
    type: "user",
    message: t.pushed[0].message,
    parent_tool_use_id: null,
    uuid: t.pushed[0].uuid,
    session_id: "s",
    isReplay: true,
  });

  it("T16: an idle-time wake (no prompt) ⇒ running, then idle; content between them; repeats not re-sent", async () => {
    const t = setup();
    await feed(t, [
      sys("session_state_changed", { state: "running" }),
      sys("session_state_changed", { state: "running" }),
      {
        type: "assistant",
        session_id: "s",
        parent_tool_use_id: null,
        uuid: randomUUID(),
        message: {
          role: "assistant",
          content: [{ type: "tool_use", id: "toolu_w", name: "Read", input: {} }],
        },
      },
      {
        type: "result",
        subtype: "success",
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
      },
      sys("session_state_changed", { state: "requires_action" }),
      sys("session_state_changed", { state: "idle" }),
    ]);
    expect(states(t.wire).map((s) => s.state)).toEqual(["running", "requires_action", "idle"]);
    for (const s of states(t.wire)) {
      expect(s).toEqual({ sessionId: "s", at: expect.stringMatching(/Z$/), state: s.state });
    }
    // Ordering on the wire: running before the wake's content, idle after it.
    const kinds = t.wire.map((w) =>
      w.k === "ext" && w.method === SESSION_STATE_NOTIFICATION ? w.params.state : w.k,
    );
    expect(kinds.indexOf("running")).toBeLessThan(kinds.indexOf("update"));
    expect(kinds.lastIndexOf("update")).toBeLessThan(kinds.indexOf("idle"));
  });

  it("T16: during a prompt none is sent — and the next idle-time wake is still framed", async () => {
    vi.useRealTimers();
    const t = setup();
    const realFeed = async (msgs: any[]) => {
      for (const m of msgs) {
        t.push(m);
        await new Promise((r) => setTimeout(r, 5));
      }
    };
    const p = t.agent.prompt({ sessionId: "s", prompt: [{ type: "text", text: "go" }] });
    await new Promise((r) => setTimeout(r, 5));
    await realFeed([
      replayOf(t),
      sys("session_state_changed", { state: "running" }),
      sys("session_state_changed", { state: "idle" }),
    ]);
    await p;
    expect(states(t.wire)).toHaveLength(0);
    await realFeed([
      sys("session_state_changed", { state: "running" }),
      sys("session_state_changed", { state: "idle" }),
    ]);
    expect(states(t.wire).map((s) => s.state)).toEqual(["running", "idle"]);
  });
});
