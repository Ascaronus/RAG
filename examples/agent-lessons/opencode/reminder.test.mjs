/**
 * Node test suite for the pure reminder logic (RAG-73). Run with:
 *   node --test examples/agent-lessons/opencode/reminder.test.mjs
 * (the pytest wrapper tests/test_lessons_plugin.py runs this file when
 * node is available and skips it otherwise).
 */
import test from "node:test"
import assert from "node:assert/strict"

import {
  normalizeEntry,
  mergeEntries,
  parseSavedLessons,
  parseReconcileResults,
  extractLessonLineIds,
  extractInputIds,
  classifyLessonToolEvent,
  scopeSuggestion,
  buildReminderBlock,
} from "./reminder.mjs"

const ID_A = "a5d2da1b" + "1234567890abcdef12345678" // 32 hex chars
const ID_B = "101c529e" + "abcdef0123456789abcdef01"

test("normalizeEntry: legacy id string becomes an id-only entry", () => {
  const entry = normalizeEntry("  " + ID_A + "  ")
  assert.equal(entry.id, ID_A)
  assert.equal(entry.title, "")
  assert.equal(entry.via, "bridge")
})

test("normalizeEntry: object entries keep the rich fields", () => {
  const entry = normalizeEntry({
    id: ID_A,
    title: "Fix the lock timeout",
    excerpt: "Goal: make the suite green",
    kb: "infra",
    repo: "Ascaronus/RAG",
    via: "mcp",
  })
  assert.equal(entry.title, "Fix the lock timeout")
  assert.equal(entry.excerpt, "Goal: make the suite green")
  assert.equal(entry.kb, "infra")
  assert.equal(entry.via, "mcp")
})

test("normalizeEntry: no id -> null; long values are cut", () => {
  assert.equal(normalizeEntry({ title: "x" }), null)
  assert.equal(normalizeEntry(""), null)
  assert.equal(normalizeEntry(null), null)
  assert.equal(normalizeEntry(42), null)
  const long = normalizeEntry({ id: ID_A, title: "x".repeat(500) })
  assert.equal(long.title.length, 300)
})

test("mergeEntries: dedupes by id, newer content wins, order preserved", () => {
  const existing = normalizeEntry(ID_A)
  const merged = mergeEntries([existing], [
    { id: ID_A, title: "New title", excerpt: "New gist" },
    { id: ID_B, title: "Second" },
  ])
  assert.equal(merged.length, 2)
  assert.equal(merged[0].id, ID_A)
  assert.equal(merged[0].title, "New title")
  assert.equal(merged[1].id, ID_B)
  assert.deepEqual(mergeEntries(null, null), [])
  assert.deepEqual(mergeEntries([existing], [{ id: "" }]), [existing])
})

test("parseSavedLessons: prefers the rich lessons array", () => {
  const entries = parseSavedLessons({
    lesson_ids: [ID_A],
    lessons: [{ id: ID_A, title: "T", excerpt: "E" }],
  })
  assert.equal(entries.length, 1)
  assert.equal(entries[0].title, "T")
})

test("parseSavedLessons: falls back to legacy lesson_ids", () => {
  const entries = parseSavedLessons({ lesson_ids: [ID_A, ID_B] })
  assert.deepEqual(entries.map((e) => e.id), [ID_A, ID_B])
  assert.equal(entries[0].title, "")
})

test("parseSavedLessons: malformed status -> []", () => {
  assert.deepEqual(parseSavedLessons(null), [])
  assert.deepEqual(parseSavedLessons({}), [])
  assert.deepEqual(parseSavedLessons({ lessons: "nope", lesson_ids: 5 }), [])
})

test("parseReconcileResults: keeps only valid draft/resolved/unknown rows", () => {
  const rows = parseReconcileResults({
    results: [
      { id: ID_A, state: "draft" },
      { id: ID_B, state: "resolved" },
      { id: ID_A, state: "unknown" },
      { id: "", state: "draft" },
      { id: ID_A, state: "exploded" },
      "junk",
    ],
  })
  assert.deepEqual(rows, [
    { id: ID_A, state: "draft" },
    { id: ID_B, state: "resolved" },
    { id: ID_A, state: "unknown" },
  ])
  assert.deepEqual(parseReconcileResults({ results: "nope" }), [])
})

test("extractLessonLineIds: reads the server render, dedupes", () => {
  const text =
    "Lesson " + ID_A + " confirmed (status=confirmed).\n" +
    "noise Lesson " + ID_A + " (status=draft, revision=1)\n" +
    "Lesson not found / not visible."
  assert.deepEqual(extractLessonLineIds(text), [ID_A])
  assert.deepEqual(extractLessonLineIds(""), [])
})

test("extractInputIds: reads the tool input id", () => {
  assert.deepEqual(extractInputIds('{"id": "' + ID_B + '"}'), [ID_B])
  assert.deepEqual(extractInputIds("{}"), [])
})

const SAVE_OUTPUT =
  "Lesson " + ID_A + " (status=draft, revision=1)\n" +
  "saved as a draft; it is searchable only after confirm_lesson."

test("classifyLessonToolEvent: save_lesson captures id + title + scope", () => {
  const classified = classifyLessonToolEvent({
    tool: "tamir-rag_save_lesson",
    status: "success",
    output: SAVE_OUTPUT,
    input: {
      title: "Use the lessons bridge reconcile",
      context: "Goal: verify reconcile\nRepro: none",
      kb: "infra",
      repo: "Ascaronus/RAG",
    },
  })
  assert.equal(classified.kind, "save")
  assert.deepEqual(classified.ids, [ID_A])
  assert.equal(classified.title, "Use the lessons bridge reconcile")
  assert.equal(classified.excerpt, "Goal: verify reconcile\nRepro: none")
  assert.equal(classified.kb, "infra")
})

test("classifyLessonToolEvent: a duplicate save creates nothing", () => {
  const classified = classifyLessonToolEvent({
    tool: "save_lesson",
    output: "Lesson " + ID_A + " not created: a duplicate already exists.",
    input: { title: "x" },
  })
  assert.equal(classified, null)
})

test("classifyLessonToolEvent: confirm/invalidate/update are resolution markers", () => {
  const confirmed = classifyLessonToolEvent({
    tool: "tamir-rag_confirm_lesson",
    output: "Lesson " + ID_A + " confirmed (status=confirmed).",
  })
  assert.deepEqual(confirmed, { kind: "resolve", ids: [ID_A] })

  // a successful invalidate renders "Lesson <id> invalidated" -> resolve
  const invalidated = classifyLessonToolEvent({
    tool: "invalidate_lesson",
    input: { id: ID_B, reason: "wrong scope" },
    output: "Lesson " + ID_B + " invalidated (status=revoked).",
  })
  assert.deepEqual(invalidated, { kind: "resolve", ids: [ID_B] })

  // update_lesson: how "the owner explicitly keeps the draft" is recorded
  const kept = classifyLessonToolEvent({
    tool: "update_lesson",
    data: {
      tool: "update_lesson",
      input: { id: ID_A },
      output: "Lesson " + ID_A + " updated: revision 2.",
    },
  })
  assert.deepEqual(kept, { kind: "resolve", ids: [ID_A] })

  // the id may be visible only in the input when the host HIDES the output
  // (schema drift): no positive line and no error sign -> the input id is
  // the best-effort fallback so the marker still works on a drifted host
  const hidden = classifyLessonToolEvent({
    tool: "invalidate_lesson",
    input: { id: ID_B },
    output: "",
  })
  assert.deepEqual(hidden, { kind: "resolve", ids: [ID_B] })
})

test("classifyLessonToolEvent: a FAILED lesson call does not resolve", () => {
  // M1: resolution is the only destructive plugin action, so it must not
  // fire without positive evidence. The record is not there / not visible:
  // the input carries the id, but there is no "Lesson <id>" line -> the
  // reminder is NOT dropped on a guess (it stays until confirm/invalidate
  // succeeds, or the throttled --reconcile confirms the server status).
  assert.equal(classifyLessonToolEvent({
    tool: "invalidate_lesson",
    input: { id: ID_B },
    output: "Lesson not found / not visible.",
  }), null)
  // an HTTP error body without status="error" (host schema drift): same
  assert.equal(classifyLessonToolEvent({
    tool: "confirm_lesson",
    input: { id: ID_A },
    output: "error: 403 Forbidden",
  }), null)
})

test("classifyLessonToolEvent: errors, foreign tools and junk -> null", () => {
  assert.equal(
    classifyLessonToolEvent({ tool: "save_lesson", status: "error",
                                output: SAVE_OUTPUT }),
    null,
  )
  assert.equal(classifyLessonToolEvent({ tool: "Bash", output: SAVE_OUTPUT }),
               null)
  assert.equal(classifyLessonToolEvent({ tool: "search_lessons",
                                         output: "Lesson " + ID_A }), null)
  assert.equal(classifyLessonToolEvent(null), null)
  assert.equal(classifyLessonToolEvent({}), null)
  // save without an id in the output cannot be reminded about
  assert.equal(
    classifyLessonToolEvent({ tool: "save_lesson", output: "ok" }),
    null,
  )
})

test("scopeSuggestion: entry fields win over the plugin defaults", () => {
  assert.equal(scopeSuggestion({ kb: "infra", repo: "Ascaronus/RAG" }),
               "kb=infra, repo=Ascaronus/RAG (proposed)")
  assert.equal(scopeSuggestion({}, { kb: "infra" }),
               "kb=infra (proposed); repo: ask the owner")
  assert.equal(scopeSuggestion({}, { repo: "Ascaronus/RAG" }),
               "repo=Ascaronus/RAG (proposed); kb: ask the owner")
  assert.equal(scopeSuggestion({}, {}),
               "ask the owner where to save (no default configured)")
})

test("buildReminderBlock: repeats, describes, offers the three parts", () => {
  const block = buildReminderBlock(
    [{ id: ID_A, title: "Fix the lock timeout",
       excerpt: "Goal: make the suite green", kb: "infra",
       repo: "Ascaronus/RAG" }],
    {},
  )
  // criterion 1: the reminder repeats until resolved
  assert.match(block, /repeats at every context build/i)
  assert.match(block, /KEEP ASKING/i)
  // criterion 2: the content is there, no extra query needed
  assert.ok(block.includes(ID_A))
  assert.ok(block.includes("Fix the lock timeout"))
  assert.ok(block.includes("Goal: make the suite green"))
  // criterion 3: description + options + concrete scope proposal
  assert.match(block, /publish \/ revoke \/ keep as draft/i)
  assert.ok(block.includes("kb=infra, repo=Ascaronus/RAG (proposed)"))
  assert.match(block, /confirm_lesson .*ONLY with the owner's explicit yes/s)
})

test("buildReminderBlock: id-only entry says where the content comes from", () => {
  const block = buildReminderBlock([{ id: ID_A }], { kb: "infra" })
  // L4: the fallback wording must not claim the draft was "saved directly
  // via MCP in this session" -- id-only entries also cover legacy storage
  // records whose content was never in this session. It now points at
  // search_lessons (status=draft) as the source of the content.
  assert.match(block, /fetch the draft content via search_lessons/i)
  assert.match(block, /status=draft/i)
  assert.ok(block.includes("kb=infra (proposed); repo: ask the owner"))
})

test("buildReminderBlock: no entries -> empty string", () => {
  assert.equal(buildReminderBlock([]), "")
  assert.equal(buildReminderBlock(null), "")
})
