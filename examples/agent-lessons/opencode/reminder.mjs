/**
 * Pure reminder logic for the RAG lessons OpenCode plugin (RAG-73).
 *
 * Every function here is dependency-free and side-effect free, so the
 * plugin (index.ts, loaded by the OpenCode host) and the node test suite
 * (reminder.test.mjs) share exactly the same code. The plugin stays thin:
 * it wires these helpers to the host context (storage, hooks, spawn).
 *
 * The contract this module implements (RAG-73):
 *
 * 1. a pending draft reminder REPEATS at every context build until the
 *    draft is resolved (confirmed / revoked / explicitly kept), it is
 *    never a one-time injection;
 * 2. the reminder carries the draft title and a short excerpt, so the
 *    agent can ask the owner in human words without extra queries;
 * 3. the question to the owner always has three parts: a human description
 *    of the lesson, the options publish / revoke / keep as draft, and a
 *    concrete save-scope proposal (kb/repo) with a default;
 * 4. drafts saved directly via the MCP save_lesson tool are captured too
 *    (classifyLessonToolEvent), not only the ones delivered by the bridge;
 * 5. resolution is tracked by a marker: a successful confirm_lesson /
 *    invalidate_lesson / update_lesson tool call for a pending id removes
 *    it, and the bridge --reconcile mode verifies the status on the server
 *    (parseReconcileResults) before a reminder is dropped.
 */

const MAX_ID = 100
const MAX_TITLE = 300
const MAX_EXCERPT = 600
const MAX_SCOPE = 200
const MAX_TEXT = 200000

// Lesson ids are uuid4().hex on the server (32 hex chars); the dashed
// uuid form is accepted too (a client may echo one back).
const HEX_ID_RE = /\b[0-9a-fA-F]{32}\b/
const UUID_ID_RE =
  /\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b/
// The server renders saved/confirmed/invalidated records as
// "Lesson <id> (status=..." / "Lesson <id> confirmed ..." /
// "Lesson <id> updated: ..." / "Lesson <id> invalidated ...".
const LESSON_LINE_RE =
  /Lesson ((?:[0-9a-fA-F]{32})|(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}))\s*[( ]/g
const INPUT_ID_RE =
  /"id"\s*:\s*"((?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})|(?:[0-9a-fA-F]{32}))"/g
const INPUT_TITLE_RE = /"title"\s*:\s*"((?:[^"\\]|\\.)*)"/
const INPUT_CONTEXT_RE = /"context"\s*:\s*"((?:[^"\\]|\\.)*)"/
const INPUT_KB_RE = /"kb"\s*:\s*"((?:[^"\\]|\\.)*)"/
const INPUT_REPO_RE = /"repo"\s*:\s*"((?:[^"\\]|\\.)*)"/

function cut(value, limit) {
  try {
    if (value === null || value === undefined) return ""
    const text = typeof value === "string" ? value : String(value)
    return text.slice(0, limit)
  } catch {
    return ""
  }
}

function unescapeJsonString(raw) {
  return raw.replace(/\\(u[0-9a-fA-F]{4}|.)/g, (_match, group) => {
    if (group[0] === "u") {
      return String.fromCharCode(parseInt(group.slice(1), 16))
    }
    if (group === "n") return "\n"
    if (group === "t") return "\t"
    if (group === "r") return ""
    return group
  })
}

function matchField(text, re) {
  const match = re.exec(text || "")
  return match ? unescapeJsonString(match[1]) : ""
}

/**
 * One pending draft, normalized from any shape:
 * - a bare id string (the legacy pending store format);
 * - a bridge status entry {"id", "title", "excerpt", "kb", "repo"};
 * - a tool-hook capture {"id", "title", "excerpt", "kb", "repo", "via"}.
 * Returns null when there is no usable id.
 */
export function normalizeEntry(raw, via = "bridge") {
  if (typeof raw === "string") {
    const id = cut(raw, MAX_ID).trim()
    if (!id) return null
    return { id, title: "", excerpt: "", kb: "", repo: "", via }
  }
  if (!raw || typeof raw !== "object") return null
  const id = cut(raw.id, MAX_ID).trim()
  if (!id) return null
  return {
    id,
    title: cut(raw.title, MAX_TITLE).trim(),
    excerpt: cut(raw.excerpt, MAX_EXCERPT).trim(),
    kb: cut(raw.kb, MAX_SCOPE).trim(),
    repo: cut(raw.repo, MAX_SCOPE).trim(),
    via: raw.via === "mcp" ? "mcp" : "bridge",
  }
}

/**
 * Merge incoming entries into the existing per-session list: an id seen
 * twice keeps its first position and takes the newer content (a re-save
 * enriches a legacy id-only entry); unknown ids append in order.
 */
export function mergeEntries(existing, incoming) {
  const merged = Array.isArray(existing) ? [...existing] : []
  for (const raw of Array.isArray(incoming) ? incoming : []) {
    const entry = normalizeEntry(raw)
    if (!entry) continue
    const index = merged.findIndex((item) => item.id === entry.id)
    if (index >= 0) merged[index] = entry
    else merged.push(entry)
  }
  return merged
}

/**
 * The saved drafts from one bridge status JSON: the rich ``lessons``
 * array (id + title + excerpt + scope) when present, else the legacy
 * ``lesson_ids`` array (ids only). Never throws; never returns null.
 */
export function parseSavedLessons(status) {
  if (!status || typeof status !== "object") return []
  const out = []
  if (Array.isArray(status.lessons)) {
    for (const item of status.lessons) {
      const entry = normalizeEntry(item, "bridge")
      if (entry) out.push(entry)
    }
  }
  if (out.length === 0 && Array.isArray(status.lesson_ids)) {
    for (const id of status.lesson_ids) {
      const entry = normalizeEntry(id, "bridge")
      if (entry) out.push(entry)
    }
  }
  return out
}

/**
 * The per-id outcomes of one bridge ``--reconcile`` answer:
 * ``[{id, state}]`` with state draft | resolved | unknown. Invalid
 * entries and states are dropped; a malformed answer yields [].
 */
export function parseReconcileResults(status) {
  if (!status || typeof status !== "object") return []
  if (!Array.isArray(status.results)) return []
  const out = []
  for (const item of status.results) {
    if (!item || typeof item !== "object") continue
    const id = cut(item.id, MAX_ID).trim()
    if (!id) continue
    if (item.state === "draft" || item.state === "resolved" ||
        item.state === "unknown") {
      out.push({ id, state: item.state })
    }
  }
  return out
}

/**
 * The lesson ids mentioned in rendered server text ("Lesson <id> ..."),
 * deduplicated, order preserved. Used to read confirm/invalidate/save
 * tool outputs, whose shapes may drift between CLI versions.
 */
export function extractLessonLineIds(text) {
  const source = cut(text, MAX_TEXT)
  const out = []
  for (const match of source.matchAll(LESSON_LINE_RE)) {
    const id = cut(match[1], MAX_ID)
    if (id && !out.includes(id)) out.push(id)
  }
  return out
}

/** The lesson ids in a tool INPUT object (confirm/invalidate carry it). */
export function extractInputIds(inputText) {
  const source = cut(inputText, MAX_TEXT)
  const out = []
  for (const match of source.matchAll(INPUT_ID_RE)) {
    const id = cut(match[1], MAX_ID)
    if (id && !out.includes(id)) out.push(id)
  }
  return out
}

function stringifyCandidates(...values) {
  for (const value of values) {
    if (value === null || value === undefined) continue
    if (typeof value === "string" && value.trim()) return value
    try {
      const text = JSON.stringify(value)
      if (text && text !== "{}" && text !== "null") return text
    } catch {
      // an unstringifiable candidate: try the next one
    }
  }
  return ""
}

/**
 * Classify one tool-execution event against the lesson tools (RAG-73
 * criteria 1 and 4). The host event schema may drift between CLI
 * versions, so every field is read defensively (``data`` -> ``properties``
 * -> top level; the tool name may carry an MCP server prefix).
 *
 * Returns null when the event is not a successful lesson-tool call, else:
 * - ``{kind: "resolve", ids}`` for confirm_lesson / invalidate_lesson /
 *   update_lesson: the ids whose reminder must stop (the resolution
 *   marker; an update_lesson revision is how "the owner explicitly keeps
 *   the draft" is recorded -- see the README);
 * - ``{kind: "save", ids, title, excerpt, kb, repo}`` for save_lesson:
 *   a draft saved DIRECTLY via MCP in this session, captured for the
 *   reminder. A duplicate answer ("not created") yields null: the record
 *   already exists and reminding about it again would be noise.
 */
export function classifyLessonToolEvent(event) {
  try {
    if (!event || typeof event !== "object") return null
    const details =
      event.data && typeof event.data === "object"
        ? event.data
        : event.properties && typeof event.properties === "object"
          ? event.properties
          : {}
    const status = event.status ?? details.status
    if (status === "error") return null
    const names = [
      event.tool, details.tool, details.toolName, event.toolName,
      details.tool && typeof details.tool === "object"
        ? (details.tool.name ?? details.tool.id)
        : undefined,
    ]
    let toolName = ""
    for (const candidate of names) {
      if (typeof candidate === "string" && candidate.trim()) {
        toolName = candidate.trim()
        break
      }
    }
    if (!toolName) return null
    const outputText = stringifyCandidates(
      event.output, details.output, event.result, details.result,
      details.text,
    )
    const inputText = stringifyCandidates(
      event.input, details.input, event.arguments, details.arguments,
      details.toolInput, details.tool_input,
    )
    const lower = toolName.toLowerCase()
    if (/(confirm|invalidate|update)_lesson/.test(lower)) {
      // Resolution is the plugin's only DESTRUCTIVE action (it drops the
      // pending reminder), so it must not fire on a guess (RAG-73: a
      // reminder is never lost, and never dropped while the record is
      // still a draft).
      // 1) POSITIVE evidence: the server rendered "Lesson <id>
      //    confirmed / invalidated / updated" in the tool output.
      const outputIds = extractLessonLineIds(outputText)
      if (outputIds.length > 0) {
        return { kind: "resolve", ids: [...new Set(outputIds)] }
      }
      // 2) The output shows an error (a failed call -- 403/500, "Lesson
      //    not found / not visible", or a host schema drift that hides
      //    status="error"): the draft is NOT resolved, keep reminding.
      if (/(error|failed|fail|denied|forbidden|unauthorized|not found|not visible|exception|\b[45][0-9][0-9]\b)/i
            .test(outputText)) {
        return null
      }
      // 3) The output is hidden/generic (no positive line, no error sign):
      //    fall back to the id the agent passed in the tool input. This is
      //    best effort for a drifted host schema; on the verified CLI the
      //    positive line in (1) is what normally resolves.
      const inputIds = extractInputIds(inputText)
      if (inputIds.length > 0) {
        return { kind: "resolve", ids: [...new Set(inputIds)] }
      }
      return null
    }
    if (/save_lesson/.test(lower)) {
      // a duplicate save creates no record: nothing new to remind about
      if (/not created/i.test(outputText)) return null
      const ids = extractLessonLineIds(outputText)
      if (ids.length === 0) return null
      return {
        kind: "save",
        ids,
        title: cut(matchField(inputText, INPUT_TITLE_RE), MAX_TITLE),
        excerpt: cut(matchField(inputText, INPUT_CONTEXT_RE), MAX_EXCERPT),
        kb: cut(matchField(inputText, INPUT_KB_RE), MAX_SCOPE),
        repo: cut(matchField(inputText, INPUT_REPO_RE), MAX_SCOPE),
      }
    }
    return null
  } catch {
    return null
  }
}

/** The concrete save-scope proposal for one entry (RAG-73 criterion 3). */
export function scopeSuggestion(entry, opts = {}) {
  const kb = (entry && entry.kb) || opts.kb || ""
  const repo = (entry && entry.repo) || opts.repo || ""
  if (kb && repo) return `kb=${kb}, repo=${repo} (proposed)`
  if (kb) return `kb=${kb} (proposed); repo: ask the owner`
  if (repo) return `repo=${repo} (proposed); kb: ask the owner`
  return "ask the owner where to save (no default configured)"
}

/**
 * The reminder block injected into the context at EVERY build while a
 * draft is unresolved (RAG-73 criterion 1 -- it repeats, it is not
 * consumed) and the fixed question format for the owner (criterion 3):
 * a human description of the lesson, the options publish / revoke / keep
 * as draft, and a concrete kb/repo proposal. ``opts`` carries the
 * plugin's default scope (options.kb / options.repo, env
 * RAG_LESSONS_KB / RAG_LESSONS_REPO).
 */
export function buildReminderBlock(entries, opts = {}) {
  const list = Array.isArray(entries) ? entries : []
  if (list.length === 0) return ""
  const lines = [
    "Pending RAG lesson draft(s) from this session -- still unresolved " +
      "(not confirmed/revoked). Ask the owner NOW via the question tool " +
      "(Question Dialog) and KEEP ASKING at the following turns until the " +
      "owner answers; do not postpone the question to the final report. " +
      "This reminder repeats at every context build until each draft is " +
      "resolved: confirm_lesson/invalidate_lesson stop it automatically; " +
      "when the owner explicitly keeps a draft, record that decision with " +
      "update_lesson (for example a tag owner-kept) so the reminder stops.",
    "For each draft ask in human words, in one question: (1) what the " +
      "lesson is about -- use the title and gist below; (2) the options: " +
      "publish / revoke / keep as draft; (3) a concrete save scope. " +
      'Example: "Lesson draft: <title> -- <gist in one sentence>. Where ' +
      "to save: kb=X, repo=Y (proposed). Publish there / revoke / keep " +
      "as draft?\"",
  ]
  for (const raw of list) {
    const entry = normalizeEntry(raw)
    if (!entry) continue
    const title = entry.title ||
      "(no title captured -- fetch the draft content via search_lessons " +
      "(status=draft) and describe it in human words)"
    const gist = entry.excerpt ? ` | gist: ${entry.excerpt}` : ""
    lines.push(
      `- id=${entry.id} | title: ${title}${gist} | scope proposal: ` +
        `${scopeSuggestion(entry, opts)}`,
    )
  }
  lines.push(
    "confirm_lesson (tamir-rag MCP tool) ONLY with the owner's explicit " +
      "yes; invalidate_lesson on refusal; leave the draft untouched on no " +
      "answer. The scope is fixed at save time (confirm_lesson takes only " +
      "the id, update_lesson has no kb/repo): to publish WITH a different " +
      "scope, fetch the draft content (search_lessons, status=draft), " +
      "re-save it with save_lesson passing the chosen kb/repo and no " +
      "event_id, confirm the returned id and invalidate_lesson the old " +
      "draft only when the re-save created a different record.",
  )
  return lines.join("\n")
}
