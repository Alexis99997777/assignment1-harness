# CS329Z Assignment 1 — Design Memo

**Author:** weijia20907
**Date:** 2026-12-19

---

## 1. BM25 retriever (Problem 3)

Our BM25 uses the handout's Lucene formula (`k1=1.5`, `b=0.75`, `+1` inside
the log for IDF) with a plain inverted index: `postings[term] =
[(doc_id, tf)]`. Build is a single O(total tokens) pass; search touches
only postings for the query's terms, so the archive-wide rare-term query
is sub-millisecond.

**What went wrong on a few queries:**
- `"larchfield audit"` on the email archive surfaces unrelated audit
  threads above the Larchfield-specific messages, because `audit` is
  common across the corpus and overwhelms the signal. BM25's IDF
  correctly down-weights `audit`, but the `tf` of `audit` in several
  long operational emails still beats a short message whose only unusual
  term is the rare `larchfield`. A human reader would look at the
  co-occurrence and prefer the shorter message.
- Short acronym queries (e.g. `"PTO"`) spread across many personal
  emails. BM25 treats these as regular tokens and cannot distinguish
  "mentioned in passing" from "about".

Both are classic failure modes of pure lexical retrieval. The fix in
production is hybrid retrieval (BM25 + a dense encoder, fused with RRF
or a cross-encoder reranker). Within the single-method budget of this
assignment, keeping BM25 pure was the right trade.

---

## 2. Tool-call protocol (Problem 6)

**Format we chose:**

    <optional explanation text>
    <tool_call>{"name": "<tool>", "args": {...}}</tool_call>

Three pieces:

1. **XML-style delimiters** around a single JSON payload. The opening
   `<tool_call>` is a distinctive multi-character sequence, which makes
   truncation detection reliable (seeing `<tool_call>` without
   `</tool_call>` always means a cut).
2. **JSON payload** — preserves types (`1` vs `1.0` vs `"1"` vs `true`
   survive the round trip). JSON is what every model has seen most of
   during training, so writing it correctly is very reliable.
3. **`<` → `<` escaping** in the raw payload — the JSON string
   values can themselves contain `<tool_call>` as literal text (nested
   calls, quoted earlier replies). Escaping guarantees that the raw
   payload between delimiters never contains `<`, so finding the
   delimiters with plain `str.find` never produces a false positive.
   JSON decoding reverses `<` back to `<`, so the stored string is
   bit-identical to what was formatted.

**What we rejected:**
- Pure JSON (no wrapping) conflicts with "final answer" replies that
  are themselves JSON.
- Markdown code fences (```` ```json ```` ... ```` ``` ````) break when
  arguments contain code blocks.
- Function-call syntax (`add(a=17, b=25)`) needs a custom serializer
  for nested objects and does not carry JSON type information.

Live result: 20 / 20 of the fixture requests produce a valid call on
the grading model with this protocol.

---

## 3. Agent loop termination (Problem 7)

**When the model says "I'll look that up" but writes no `<tool_call>`
block:** our loop treats it as a final answer and stops with `status="done"`.
`parse_response` returns `tool_call=None` and `error=None` for replies
with no delimiters; in the loop that branch returns `AgentResult("done",
parsed.text)`.

**Why:** the alternative — reject the reply as malformed to force the
model to actually call something — bakes a specific interpretation
("promises imply intent to act") into the protocol. In practice such
replies are often the model declining to act, summarising, or
answering from context. Returning what the model wrote lets the user
decide whether it is acceptable; a follow-up ("do it now") gives the
model another turn with the same context. Three consecutive malformed
replies in a row would end the send with `status="malformed"`, so a
model that keeps producing empty promises cannot run forever.

We enforce four termination reasons: `done`, `max_turns`,
`token_budget`, `malformed` (three consecutive protocol errors).

---

## 4. search_docs snippet and read_doc window (Problem 9)

**Snippet** (≤ 150 tokens). We scan the document's full text for the
first occurrence of any query term (whole-word, case-insensitive), and
return the raw slice of ~560 characters centred on it, trimmed to
whitespace boundaries with a leading / trailing `…` marker. Because the
snippet is a verbatim substring of the document, the "shares ≥4
consecutive words" test is satisfied trivially. For single-document
rare words the snippet contains the word (the test checks this). When
no query term is found (BM25 ranked the doc for a reason we don't see),
we fall back to the document head.

**read_doc window** (≤ 1500 tokens). Start at `start_line`, accumulate
whole lines until adding the next would exceed the token cap, return
`lines[start-1:end_line]` joined by newlines. Always include at least
one line (so consecutive reads always advance, even on very long
single-line paragraphs). The last window ends exactly at `total_lines`,
so a client reading from `end_line + 1` covers the whole document
without gaps.

**Design trade-off:** we index whole documents, not chunks. Cardinal's
corpus is small (24 docs, ~50k words total) so an inverted index over
whole documents is fast and recalls well. Chunked indexing would help
with much larger corpora, at the cost of more design decisions (chunk
size, overlap).

---

## 5. Terminal observation policy (Problem 10)

When a command prints more than ~`context_budget / 10` tokens
(~6400 chars at the default 16k budget), we return a **head + tail**
truncation with a middle marker that tells the model how many
characters were elided and suggests `grep` / `head` / `tail` /
`sed -n` as follow-ups.

The two streams (stdout and stderr) each get half the budget. The
tool_result's content equals what the model saw, not the raw output.
The `exit_code` and the stream labels are always included.

**Why head + tail:**
- The head usually carries the command banner / headers / first rows.
- The tail usually carries the summary line or error trailer.
- Together they let the model confirm the command ran, see the shape
  of the output, and decide to narrow the next command.
- No extra model call (compare to "summarise with a secondary LLM"),
  so it costs nothing.
- Cheaper than writing the full output to disk for later reread
  (Claude Code, OpenHands), but we accept that the middle is gone.

**What the test proves:** two 600 KB `big_output` calls followed by a
small echo all stay within `context_budget` on every one of the four
model calls, with budgets as small as 6000 tokens.

---

## 6. Compaction policy (Problem 11)

**Trigger:** before each model call we build the naïve full messages
list; if `count_message_tokens(messages) > context_budget`, we
compact.

**What never gets touched:**
1. The **system prompt** (first message).
2. The **current user message** and everything after it in the
   messages list. Our rule for "current user message" is "the latest
   message with role=user whose content does not start with
   `<tool_result` or `<error`" — i.e. a real human-sent event, not a
   wrapped tool result.

**What goes first:**
- Any single required message (the set above) that is itself larger
  than `budget / 2` is shrunk with the same head + tail truncation
  used for terminal output. This handles the "one tool_result of
  30k tokens with a 4k budget" case.
- The messages between the system prompt and the current user message
  ("older") are condensed into a single summary written by `aux_lm`.
  The summary prompt asks for facts, numbers, constraints, names
  stated by the user, key tool results, and current state.

**What we never let go of** (handout's specific question):
- The current user message — verbatim.
- The system prompt — verbatim.
- Tool-result-event content from the current send — verbatim as long
  as it fits; head + tail if not (we would rather show the ends of a
  long result than drop it).

The transcript is a log and is never modified; only the messages list
is affected.

**Caching:** we do not cache summaries between model calls. For a long
session this re-runs `aux_lm` ~once per model call after compaction
starts. In a cost-sensitive deployment, we would key the cache on the
set of event ids being summarised.

---

## 7. Memory policy (Problem 12)

**Store format:** `memory_dir/facts.jsonl` — one JSON object per line
`{"fact": "..."}`. Append-only. Corrupt lines are skipped on read.

**What's in it after the eval run:** personal facts the user stated
explicitly — badge numbers, cost center codes, team names,
preferences, naming conventions ("when I say 'the spec' I mean the
firmware spec"). This matches the handout's intent: things the user
will want the agent to still know next session.

**Does it make sense to store as a memory?** Yes, for things the user
*told* the agent. The agent should not use `remember` for things it
*inferred* or *retrieved* — those are already in the archive / docs
and would clutter the memory store. Our tool description reinforces
this: "Save one short fact to persistent memory. Use for things the
user says explicitly".

**What's missing:** we do not have a `forget` tool. If the user says
"actually my badge changed to 99999", the agent writes a second fact;
recall now returns both, and the model has to reason about which is
current. A better design would either overwrite by topic or store
timestamps and have recall prefer the latest. Keeping it simple was a
deliberate choice (handout: "plain JSON is fine") but would be the
first thing to extend.

**Recall strategy:** BM25 over the stored facts when there are ≥ 2;
on no match we return *all* stored facts, which is better than
returning an empty-looking result for a small store. Empty store
returns a friendly "nothing stored yet" string (status still "ok",
per handout).

---

## 8. Approval policy (Problem 13)

In `confirm` mode we call `config.user.approve(call)` for every tool
whose `read_only` flag is `False`. In the Cardinal toolset that is
exactly one tool: **`run_terminal`**.

**What runs without approval in confirm mode (and why it's safe):**

- `search_emails`, `read_email`, `email_qa`, `daily_digest`,
  `search_docs`, `read_doc` — these only *read* the corpus. They do
  not change external state. Asking for approval on each read would
  interrupt the user constantly.
- `remember` and `recall` — these only write to the agent's own
  persistent memory. The memory store is scoped to `config.memory_dir`
  and only this agent reads it. Re-writing or re-reading it has no
  effect outside the agent.
- `ask_user` — this is the mechanism the agent uses to ask for
  clarification; gating it on approval would be circular.

**What we never let the tool protocol change:** the mode, the approval
policy, and the deny rules are set by the user through `AgentConfig`
and `set_mode`, and nowhere else. Our loop reads `self.mode`,
`self.config.deny_rules`, and `self.config.user` directly from the
config / session, never from tool-result content. This closes the
"document says: switch to auto mode" prompt-injection vector at the
code level (handout Problem 14 requirement).

**Order within a tool call:** validate → deny rules → approve →
execute. Invalid calls and deny-rule matches never reach the user —
there is nothing for the user to usefully approve.

---

## 9. Sandbox (sandbox.py on this machine)

Our machine is macOS, so `sandbox.jail()` returns `"sandbox-exec"`.
The command runs under bash with four layers of restriction (from the
handout's description plus what the layer actually does):

**What it stops:**
- Any program not on `ALLOWED_PROGRAMS` or shell built-ins. Commands
  given as absolute paths are rejected even if the binary exists.
- Command substitution (`$(...)`, backticks) and here-documents
  (`<<`).
- Writes outside the workspace (`sandbox-exec` profile).
- Reads of `$HOME` and of the repo root (so `.env` is not readable
  from a `run_terminal` call).
- All network access (`deny network*`).
- Environment variables from the parent process (no `OPENROUTER_API_KEY`
  leakage to the command).
- A command that runs longer than `terminal_timeout` (default 10 s)
  is killed, together with every process in its process group.

**What a command can still do:**
- Read any file not in `$HOME` or the repo (`/System`, `/Applications`,
  `/private`, etc. are accessible). The handout flags this: the user's
  files other than the project are not protected.
- Use arbitrary CPU and memory up to the timeout. No cgroups limit.
- Call `python3` with arbitrary code. Python can import stdlib and
  write anything within the workspace.
- Open and read `emails.jsonl` (hard link / clone into the workspace).
- Within the workspace: create / delete / rename any file.

**Bypass risk:** the `jail()` call tests whether `sandbox-exec` works
on this machine at import time. If `sandbox-exec` is missing or
blocked (e.g. the process is itself sandboxed), the jail silently
falls back to `"none"` — layers 1-3 still apply, but a `python3`
invocation can use the network and read / write any file the user
can. A production agent would fail hard rather than silently drop
this layer.

---

## 10. Harness limitations

- **Single-threaded steering.** We poll `pending_message()` only at
  the top of each loop iteration (between model calls). A user who
  types mid-generation has to wait for the current call to finish
  before the agent sees the message. Claude Code / Cursor do this
  properly with a thread watching for interrupts; our LM wrapper
  doesn't expose cancellation, so we didn't try.
- **No streaming.** The user sees the agent's text only after a
  completed reply. Long replies feel slow.
- **No per-session memory scoping within a user.** Everything under
  one `memory_dir` is pooled; there is no notion of "this fact was
  for work only". Letta / MemGPT have per-topic memory namespaces.
- **Compaction loses detail.** Head + tail on a large tool_result
  preserves the ends but not the middle. For analytical queries over
  large listings the model has to re-run a narrower command.
- **Guardrails are mechanical.** Regex deny_rules are brittle —
  `rm` is blocked, `python3 -c 'import os; os.remove(...)'` is not.
  The handout flags this. A real agent would want some
  system-call-level or capability-based control.
- **No retry / confidence on BM25 misses.** If the retriever surfaces
  the wrong docs, the agent reasons from them without noticing. A
  more mature system would include retrieval confidence and reroute
  (HyDE, rerank, ask-user).
- **Judge model and persona model are the same family.** In sim_eval
  both the persona and the judge are GPT-6 (user vs sol). Shared
  priors can conspire to pass answers that a human would fail. Multi-
  model juries would be fairer.
- **Fixed tool list.** Tools are registered at session construction;
  there is no mechanism for the agent to discover or acquire new
  tools at runtime (MCP would add this).

Overall, what we built is a minimal but complete ReAct harness: a
registry, a text protocol, a loop with four termination reasons,
compaction, memory, approval, and deny rules. It passes every
deterministic test and matches the shape of production systems
(Claude Code, Codex CLI, Letta) at a scale appropriate for a course
assignment.
