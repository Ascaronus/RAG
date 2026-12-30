/**
 * RAG lessons plugin for OpenCode V2 (plugin API verified against CLI 2.1.4).
 *
 * Purpose: collect the session experience automatically. Tool errors are
 * buffered per session and, at every execution end (succeeded / failed /
 * interrupted), the buffered attempts plus one task_end/task_failure event
 * are piped as schema v1 JSON into the CLI-agnostic lessons bridge
 * (sdk/python/rag_lessons_bridge.py). The bridge stays the single delivery
 * point: queueing, secret scrubbing and draft assembly happen there, never
 * here. The saved lesson is only a DRAFT -- confirming it (confirm_lesson)
 * is the owner's explicit decision, never this plugin's.
 *
 * Reminder model (RAG-73): every saved draft -- through the bridge OR
 * saved directly via the MCP save_lesson tool in this session -- creates a
 * pending entry (id + title + excerpt + scope) that is injected into the
 * context at EVERY build until the draft is resolved. The reminder is not
 * a one-time message: it repeats until the owner decides. A draft stops
 * reminding when (a) a confirm_lesson / invalidate_lesson tool call for
 * its id succeeds in this session (resolution marker), (b) the owner
 * explicitly keeps it and the agent records that with update_lesson, or
 * (c) the throttled server reconciliation (bridge --reconcile) finds the
 * record no longer a draft. The pure logic lives in reminder.mjs and is
 * covered by reminder.test.mjs (node --test).
 *
 * Options (plugins[].options in opencode.json(c), see opencode.snippet.jsonc):
 *   enabled     boolean   default: env RAG_LESSONS_COLLECTOR_ENABLED (truthy:
 *                         1/true/yes/on), otherwise false -- collection is
 *                         OFF unless turned on explicitly
 *   bridge      string    path to rag_lessons_bridge.py; default: env
 *                         RAG_LESSONS_BRIDGE; unresolved -> one console
 *                         warning and every hook becomes a no-op
 *   python      string    interpreter for the bridge; default: env
 *                         RAG_LESSONS_PYTHON, otherwise "python" on win32
 *                         and "python3" elsewhere
 *   mcpUrl      string    MCP endpoint for the bridge; default: env RAG_MCP_URL
 *   kb          string    lesson scope filter AND the default scope proposal
 *                         in the reminder; default: env RAG_LESSONS_KB
 *   repo        string    lesson scope filter AND the default scope proposal
 *                         in the reminder; default: env RAG_LESSONS_REPO
 *   timeoutMs   number    bridge timeout in milliseconds (default 25000)
 *
 * Registration: copy this directory to `.opencode/plugins/rag-lessons/`
 * (the host provides the `@opencode/plugin` module), or reference it from
 * the `plugins` array in opencode.json(c) with `options` (the object form
 * in opencode.snippet.jsonc next to this file). The directory holds
 * reminder.mjs (the pure reminder logic) -- copy the whole directory.
 *
 * Guarantees: opt-in (off by default -- nothing is subscribed and nothing
 * is spawned); no handler ever throws into the host (every callback and
 * every storage/push/spawn call is wrapped); the bridge calls are
 * fire-and-forget (a missing interpreter, a spawn error or a timeout never
 * touches the agent loop); the reminder is best effort -- the draft
 * decision itself (publish / revoke / keep, scope) is always the owner's.
 */
import { Plugin } from "@opencode/plugin"
import { spawn } from "child_process"
import {
  buildReminderBlock,
  classifyLessonToolEvent,
  mergeEntries,
  normalizeEntry,
  parseReconcileResults,
  parseSavedLessons,
} from "./reminder.mjs"

const TRUTHY = new Set(["1", "true", "yes", "on"])
const PENDING_KEY = "rag-lessons-pending"
const MAX_ATTEMPTS_PER_SESSION = 20
const MAX_EXCERPT = 600
const MAX_FIELD = 1800
const DEFAULT_TIMEOUT_MS = 25000
const MAX_TRACKED_SESSIONS = 256
// The server status reconciliation (bridge --reconcile) runs at most once
// per this interval per session: the context hook stays synchronous and
// cheap, a resolved draft stops reminding within one interval at the latest.
const RECONCILE_MIN_INTERVAL_MS = 60_000
const RECONCILE_MAX_ENTRIES = 20
const RECONCILE_TITLE_MAX = 200

// Minimal typing on purpose: the host event schema may drift between CLI
// versions, so every field below is read defensively (`any` + optional
// chains); a missing field only means "nothing to collect from it".

function envFlag(name: string): boolean | undefined {
  const raw = process.env[name]
  if (raw === undefined) return undefined
  return TRUTHY.has(raw.trim().toLowerCase())
}

function envText(name: string): string | undefined {
  const raw = process.env[name]
  if (raw === undefined) return undefined
  const trimmed = raw.trim()
  return trimmed === "" ? undefined : trimmed
}

function cut(value: unknown, limit: number): string {
  try {
    if (value === null || value === undefined) return ""
    const text = typeof value === "string" ? value : String(value)
    return text.slice(0, limit)
  } catch {
    return ""
  }
}

// Bounded per-session bookkeeping: a long-running host sees thousands of
// sessions over its lifetime, so every per-session map is capped and the
// oldest entry is evicted past the cap. Evicting a session only loses its
// fallback event-id counter -- the bus event id (unique per emission) is
// preferred whenever the schema provides one.
function evictOldest<T>(map: Map<string, T>): void {
  while (map.size > MAX_TRACKED_SESSIONS) {
    const oldest = map.keys().next()
    if (oldest.done) return
    map.delete(oldest.value)
  }
}

type Resolved = {
  enabled: boolean
  bridge?: string
  python: string
  mcpUrl?: string
  kb?: string
  repo?: string
  timeoutMs: number
}

function resolveOptions(raw: any): Resolved {
  const opt = raw && typeof raw === "object" ? raw : {}
  const enabled =
    typeof opt.enabled === "boolean"
      ? opt.enabled
      : (envFlag("RAG_LESSONS_COLLECTOR_ENABLED") ?? false)
  const bridge = cut(opt.bridge ?? envText("RAG_LESSONS_BRIDGE") ?? "", 1000)
  const timeoutMs =
    typeof opt.timeoutMs === "number" && opt.timeoutMs > 0
      ? opt.timeoutMs
      : DEFAULT_TIMEOUT_MS
  return {
    enabled,
    bridge: bridge || undefined,
    python:
      cut(opt.python ?? envText("RAG_LESSONS_PYTHON") ?? "", 500) ||
      (process.platform === "win32" ? "python" : "python3"),
    mcpUrl: cut(opt.mcpUrl ?? envText("RAG_MCP_URL") ?? "", 500) || undefined,
    kb: cut(opt.kb ?? envText("RAG_LESSONS_KB") ?? "", 200) || undefined,
    repo: cut(opt.repo ?? envText("RAG_LESSONS_REPO") ?? "", 200) || undefined,
    timeoutMs,
  }
}

export default Plugin.define({
  id: "rag-lessons",
  async setup(ctx: any) {
    // The whole setup is wrapped: a broken plugin must never break the host.
    try {
      const options = resolveOptions(ctx?.options)
      const registrations: any[] = []
      const controller = new AbortController()
      const attempts = new Map<string, any[]>() // sessionID -> buffered attempts
      const completed = new Map<string, number>() // sessionID -> finished runs
      const attemptSeq = new Map<string, number>() // sessionID -> attempt counter
      // sessionID -> pending draft entries (id/title/excerpt/scope); the
      // reminder REPEATS until an entry is resolved (RAG-73)
      const pending = new Map<string, any[]>()
      const lastReconcile = new Map<string, number>() // sessionID -> ts

      const cleanup = () => {
        controller.abort()
        for (const reg of registrations) {
          try {
            reg?.dispose?.()
          } catch {
            // disposal is best effort
          }
        }
      }

      if (!options.enabled) {
        return cleanup // opt-in: collect nothing, spawn nothing
      }
      if (!options.bridge) {
        console.warn(
          "rag-lessons: no bridge path resolved (set options.bridge or " +
            "RAG_LESSONS_BRIDGE); the plugin stays a no-op",
        )
        return cleanup
      }

      // -- pending draft reminders (persisted via ctx.storage) ----------------

      const persistPending = () => {
        try {
          const snapshot: Record<string, any[]> = {}
          for (const [key, value] of pending) snapshot[key] = value
          const result: any = ctx?.storage?.set?.(PENDING_KEY, snapshot)
          if (result && typeof result.catch === "function") {
            result.catch(() => {})
          }
        } catch {
          // persistence is best effort; the in-memory map still works
        }
      }

      try {
        const stored: any = ctx?.storage?.get?.(PENDING_KEY)
        const resolved: any =
          stored && typeof stored.then === "function" ? await stored : stored
        if (resolved && typeof resolved === "object") {
          for (const [sid, value] of Object.entries(resolved)) {
            // the legacy store format is a bare id list; normalizeEntry
            // accepts both shapes
            if (!Array.isArray(value) || value.length === 0) continue
            const entries = value
              .map((raw: any) => normalizeEntry(raw))
              .filter((entry: any) => entry !== null)
            if (entries.length > 0) {
              pending.set(String(sid), entries)
            }
          }
          evictOldest(pending)
        }
      } catch {
        // a missing/corrupt store only loses old reminders
      }

      const rememberPending = (sid: string, incoming: any[]) => {
        if (!sid) return
        const merged = mergeEntries(pending.get(sid) ?? [], incoming)
        if (merged.length === 0) return
        pending.set(sid, merged)
        evictOldest(pending)
        persistPending()
        // proactive notification: best effort (no channel / unknown session
        // is a no-op); the repeating context injection below is the
        // reliable reminder
        const ids = merged.map((entry: any) => entry.id)
        try {
          const result: any = ctx?.experimental?.push?.send?.({
            id: `rag-lesson-${ids[0]}`,
            sessionID: sid,
            body:
              `Lesson draft(s) saved (${ids.join(", ")}): ask the owner via ` +
              "the question tool -- describe each lesson, offer publish / " +
              "revoke / keep as draft and propose the kb/repo scope; repeat " +
              "until the owner answers.",
          })
          if (result && typeof result.catch === "function") {
            result.catch(() => {})
          }
        } catch {
          // no push channel: nothing to do
        }
      }

      // Drop one resolved lesson id from EVERY session's pending list
      // (the owner may decide in any session of this host).
      const forgetLessonId = (lessonId: string): boolean => {
        if (!lessonId) return false
        let removed = false
        for (const [sid, entries] of pending) {
          const kept = entries.filter((entry: any) => entry.id !== lessonId)
          if (kept.length !== entries.length) {
            removed = true
            if (kept.length === 0) pending.delete(sid)
            else pending.set(sid, kept)
          }
        }
        if (removed) persistPending()
        return removed
      }

      // -- the server status reconciliation (bridge --reconcile) --------------

      // Best-effort check against the server: a pending entry whose record
      // is no longer a draft (confirmed / revoked / stale) stops reminding
      // even when the decision happened outside this session. Entries
      // without a title cannot be searched for -> left to the tool markers.
      const maybeReconcile = (sid: string) => {
        try {
          const now = Date.now()
          const last = lastReconcile.get(sid) ?? 0
          if (now - last < RECONCILE_MIN_INTERVAL_MS) return
          const entries = (pending.get(sid) ?? []).filter(
            (entry: any) => entry.title,
          )
          if (entries.length === 0) return
          lastReconcile.set(sid, now)
          evictOldest(lastReconcile)
          const payload = JSON.stringify(
            entries.slice(0, RECONCILE_MAX_ENTRIES).map((entry: any) => ({
              id: entry.id,
              title: cut(entry.title, RECONCILE_TITLE_MAX),
            })),
          )
          const args: string[] = ["--reconcile", payload]
          if (options.mcpUrl) args.push("--mcp-url", options.mcpUrl)
          args.push("--timeout", String(options.timeoutMs / 1000))
          args.push("--json")
          const child = spawn(options.python, [options.bridge, ...args], {
            timeout: options.timeoutMs,
          })
          child.on("error", () => {})
          child.stdin?.on("error", () => {})
          child.stdout?.on("error", () => {})
          child.stderr?.resume()
          let out = ""
          child.stdout?.on("data", (chunk: any) => {
            out += cut(chunk, 100000)
          })
          child.on("close", () => {
            try {
              const lines = out.split(/\r?\n/)
              for (let i = lines.length - 1; i >= 0; i--) {
                const line = lines[i].trim()
                if (!line.startsWith("{")) continue
                let status: any = null
                try {
                  status = JSON.parse(line)
                } catch {
                  continue
                }
                for (const row of parseReconcileResults(status)) {
                  if (row.state === "resolved") forgetLessonId(row.id)
                }
                break
              }
            } catch {
              // an unparsable answer changes nothing (the marker path and
              // the next interval still apply)
            }
          })
          try {
            child.stdin?.end() // reconcile reads no events: close stdin at once
          } catch {
            // the child may already be dead: the error handler covers it
          }
        } catch {
          // reconciliation is best effort; the reminder never depends on it
        }
      }

      // Repeating context injection (registered exactly once): every build
      // with unresolved drafts pushes the reminder -- the agent asks the
      // owner via the question tool (the interactive in-session dialog) in
      // the fixed format (description + publish/revoke/keep + kb/repo
      // proposal). confirm_lesson stays the owner's explicit decision.
      const contextReg = ctx?.session?.hook?.("context", (event: any) => {
        try {
          const sid = cut(
            event?.data?.sessionID ??
              event?.sessionID ??
              event?.properties?.sessionID ??
              "",
            200,
          )
          if (!sid) return
          const entries = pending.get(sid)
          if (!entries || entries.length === 0) return
          const system = event?.system
          if (!Array.isArray(system)) return // nothing to inject into
          system.push({
            type: "text",
            text: buildReminderBlock(entries, {
              kb: options.kb,
              repo: options.repo,
            }),
          })
          // the entries STAY pending: the reminder repeats until resolved
          maybeReconcile(sid)
        } catch {
          // the reminder is best effort
        }
      })
      if (contextReg) registrations.push(contextReg)

      // -- the bridge call (fire and forget) ------------------------------------

      const callBridge = (taskId: string, events: any[]) => {
        if (!taskId || events.length === 0) return
        try {
          const args: string[] = ["--enabled", "--task-id", taskId]
          if (options.kb) args.push("--kb", options.kb)
          if (options.repo) args.push("--repo", options.repo)
          if (options.mcpUrl) args.push("--mcp-url", options.mcpUrl)
          args.push("--timeout", String(options.timeoutMs / 1000))
          args.push("--json")
          // the bridge script path must be the FIRST interpreter argument
          const child = spawn(options.python, [options.bridge, ...args], {
            timeout: options.timeoutMs,
          })
          // every failure mode is swallowed: the agent loop is never touched
          child.on("error", () => {})
          child.stdin?.on("error", () => {})
          child.stdout?.on("error", () => {})
          child.stderr?.resume() // never block the child on a full pipe
          let out = ""
          child.stdout?.on("data", (chunk: any) => {
            out += cut(chunk, 100000)
          })
          child.on("close", () => {
            try {
              const lines = out.split(/\r?\n/)
              for (let i = lines.length - 1; i >= 0; i--) {
                const line = lines[i].trim()
                if (!line.startsWith("{")) continue
                let status: any = null
                try {
                  status = JSON.parse(line)
                } catch {
                  continue // keep looking for the status line
                }
                // the rich form (id + title + excerpt + scope) when the
                // bridge carries it; the legacy id-only form still works
                const saved = parseSavedLessons(status)
                if (saved.length > 0) {
                  rememberPending(taskId, saved)
                }
                break
              }
            } catch {
              // unparsable status: nothing to remind about
            }
          })
          try {
            child.stdin?.write(JSON.stringify(events))
            child.stdin?.end()
          } catch {
            // the child may already be dead: the error handler covers it
          }
        } catch {
          // spawn itself failed: fire and forget
        }
      }

      // -- session lifecycle events ---------------------------------------------

      const drainAttempts = (sid: string) => {
        const buffered = attempts.get(sid) ?? []
        attempts.set(sid, [])
        evictOldest(attempts)
        return buffered
      }

      const handleEvent = (event: any) => {
        const type = cut(event?.type ?? "", 100)
        if (!type.startsWith("session.execution.")) return
        // the schema may drift: read the session id defensively (CLI 2.1.4
        // delivers it under `data`, older shapes under `properties`)
        const sid = cut(
          event?.data?.sessionID ??
            event?.properties?.sessionID ??
            event?.sessionID ??
            "",
          200,
        )
        if (!sid) return
        const phase = type.slice("session.execution.".length)
        if (
          phase !== "succeeded" &&
          phase !== "failed" &&
          phase !== "interrupted"
        ) {
          return
        }
        // The counter must stay monotonic per session: resetting it when a
        // new execution starts would reuse event ids, and the collector
        // deduplicates by event id -- a later run's task_end would be
        // silently dropped while an earlier one is still queued. The bus
        // event id (present in CLI 2.1.4) is unique per emission and is
        // preferred whenever the schema provides one.
        const count = completed.get(sid) ?? 0
        completed.set(sid, count + 1)
        evictOldest(completed)
        const runTag = cut(event?.id ?? "", 64) || `run-${count}`
        const idBase = cut(`opencode-${sid}-${runTag}`, 180)
        // the buffered tool errors ride into this execution-end call
        const events = drainAttempts(sid)
        if (phase === "succeeded") {
          events.push({
            event_id: `${idBase}-end`,
            kind: "task_end",
            task_id: sid,
            outcome: "success",
          })
        } else if (phase === "failed") {
          const details = event?.data ?? event?.properties ?? {}
          const message = cut(
            details?.error?.message ??
              details?.error ??
              event?.error?.message ??
              "",
            MAX_FIELD,
          )
          events.push({
            event_id: `${idBase}-fail`,
            kind: "task_failure",
            task_id: sid,
            error: message || "the execution failed",
          })
          events.push({
            event_id: `${idBase}-end`,
            kind: "task_end",
            task_id: sid,
            outcome: "error",
          })
        } else {
          events.push({
            event_id: `${idBase}-end`,
            kind: "task_end",
            task_id: sid,
            outcome: "unverified",
          })
        }
        callBridge(sid, events)
      }

      // subscribe WITHOUT a type filter (schema-drift protection): every
      // event is filtered and read defensively inside the loop
      const subscription: any = ctx?.event?.subscribe?.({
        signal: controller.signal,
      })
      if (
        subscription &&
        typeof subscription[Symbol.asyncIterator] === "function"
      ) {
        void (async () => {
          try {
            for await (const event of subscription) {
              try {
                handleEvent(event)
              } catch {
                // one bad event never kills the loop
              }
            }
          } catch {
            // abort or stream end: silent
          }
        })()
      }

      // -- tool errors -------------------------------------------------------------

      // a failing tool execution is buffered per session (cap 20) and rides
      // into the next execution-end bridge call
      const toolReg = ctx?.tool?.hook?.("execute.after", (event: any) => {
        try {
          // every field is read defensively: the hook payload shape may
          // drift between CLI versions (2.1.4 nests session fields under
          // `data`), and a missing field only means "nothing to buffer"
          const details = event?.data ?? event?.properties ?? {}
          const status = event?.status ?? details?.status
          if (status !== "error") return
          const sid = cut(
            event?.sessionID ??
              details?.sessionID ??
              event?.properties?.sessionID ??
              "",
            200,
          )
          if (!sid) return
          const tool = cut(
            event?.tool ?? details?.tool ?? "tool",
            100,
          )
          const message = cut(
            details?.error?.message ??
              details?.error ??
              event?.error?.message ??
              event?.error ??
              "",
            MAX_EXCERPT,
          )
          const seq = (attemptSeq.get(sid) ?? 0) + 1
          attemptSeq.set(sid, seq)
          evictOldest(attemptSeq)
          // prefer the bus event id (unique per emission); the per-session
          // counter is the fallback when the schema provides no id
          const attemptTag = cut(event?.id ?? "", 64) || `${sid}-attempt-${seq}`
          const queue = attempts.get(sid) ?? []
          if (queue.length >= MAX_ATTEMPTS_PER_SESSION) queue.shift()
          queue.push({
            event_id: cut(`opencode-${attemptTag}`, 180),
            kind: "attempt",
            task_id: sid,
            error: cut(
              `${tool}: ${message || "tool execution error"}`,
              MAX_EXCERPT,
            ),
          })
          attempts.set(sid, queue)
          evictOldest(attempts)
        } catch {
          // a tool hook never breaks the agent
        }
      })
      if (toolReg) registrations.push(toolReg)

      // -- the lesson tools: resolution markers and direct MCP saves -----------

      // A second execute.after handler (independent of the error buffer
      // above) watches the lesson tools of the tamir-rag MCP server:
      // - confirm_lesson / invalidate_lesson / update_lesson success for a
      //   pending id -> the resolution marker: the reminder stops (RAG-73
      //   criterion 1; an update_lesson revision is how an explicit
      //   "keep as draft" decision is recorded);
      // - save_lesson success -> a draft saved DIRECTLY via MCP in this
      //   session is captured into pending with the title/excerpt from the
      //   tool input, so it reminds too (criterion 4). The capture is
      //   best effort: when the host schema hides the tool input, the
      //   entry keeps its id only and the reminder points at the session
      //   content.
      const lessonToolReg = ctx?.tool?.hook?.("execute.after", (event: any) => {
        try {
          const classified = classifyLessonToolEvent(event)
          if (!classified) return
          const sid = cut(
            event?.sessionID ??
              event?.data?.sessionID ??
              event?.properties?.sessionID ??
              "",
            200,
          )
          if (classified.kind === "resolve") {
            for (const lessonId of classified.ids) forgetLessonId(lessonId)
            return
          }
          // kind === "save": a direct MCP draft of this session
          if (!sid || classified.ids.length === 0) return
          rememberPending(
            sid,
            classified.ids.map((lessonId: string) => ({
              id: lessonId,
              title: classified.title,
              excerpt: classified.excerpt,
              kb: classified.kb,
              repo: classified.repo,
              via: "mcp",
            })),
          )
        } catch {
          // a tool hook never breaks the agent
        }
      })
      if (lessonToolReg) registrations.push(lessonToolReg)

      return cleanup
    } catch {
      // the plugin must never break the host's startup
    }
  },
})
