# Architecture

```
browser widget ──WebSocket──▶ transport/websocket.py   auth, heartbeat, /exit, per-session turn lock
                                      │
                                      ▼
                              conversation/engine.py    /menu, confirmation gate, agent run, history
                               │                 │
                               ▼                 ▼
                   assistant/agent.py      conversation/store.py ──▶ Redis
                   (Pydantic AI + tools)
                               │
                               ▼
                   labmango/client.py ──HTTPS, user's bearer token──▶ LabMango /api
```

| Package | Responsibility |
| --- | --- |
| `app/labmango` | Typed async client for the LabMango API. Unwraps the `{data, meta}` envelope and raises `ApiError(status, code, message, details, request_id)` for the `{error}` envelope. `BackendUnavailable` covers network failures and timeouts. |
| `app/assistant` | The agent, its instructions and tools (`agent.py`), which tools a turn offers (`skills.py`), the lab documents (`documents.py` reads the files, `knowledge_base.py` searches them), text matching (`text.py`), the chat model for the configured endpoints (`llm.py`), the per-turn dependencies (`deps.py`), pending write actions (`actions.py`) and the user's time zone (`clock.py`). |
| `app/conversation` | The turn engine (`engine.py`), the history kept between turns (`history.py`), session persistence (`store.py`, Redis or in-memory), and token measurement and budget (`usage.py`). |
| `app/transport` | WebSocket protocol models, the connection loop, the document endpoints for administrators, and the `Services` container built at startup. |

## Backend endpoints used

| Purpose | Endpoint |
| --- | --- |
| Verify the token, user's name | `GET /users/me` |
| Booking rules for this user | `GET /labs/bench-bookings/policy` (cached per connection) |
| Free benches, busy periods | `GET /labs/benches/availability` |
| Preview a booking or change, with alternatives | `POST /labs/bench-bookings/actions/check` |
| Own bookings | `GET /labs/bench-bookings?view_side=my_booking`, `GET /labs/bench-bookings/{id}`, `GET /labs/bench-bookings/code/{code}` |
| Create, change, cancel | `POST /labs/bench-bookings`, `PATCH /labs/bench-bookings/{id}`, `POST /labs/bench-bookings/{id}/actions/cancel`, all with `Idempotency-Key` |
| Projects | `GET /labs/lab-projects/options?active_on=`, `GET /labs/lab-projects/{id}` |
| Lab status | `GET /labs/dashboard/summary` |
| Resource status: benches with lifecycle, condition, current booking and computer activity | `GET /labs/dashboard` (filters: `q`, `activity_status`, `condition`, `lifecycle_status`, `has_computing`, `is_booked`, `is_favorite`, `location`) |
| One bench with its equipment, licenses, samples and upcoming bookings | `GET /labs/dashboard/benches/{id}` |
| Rooms (cached per connection) | `GET /labs/dashboard/rooms` |
| Equipment units with properties, location, loan and calibration (lab operators) | `GET /labs/equipment` (filters: `q`, `category_id`, `status`, `condition`, `lifecycle_state`, `on_loan`, `loan_overdue`, `assigned`) |
| Equipment that can be set up on a bench, closest first, with warnings (lab operators) | `GET /labs/benches/{id}/equipment-candidates` (filters: `readiness`, `near`, `q`, `category`) |
| Bench setup templates and their check (lab operators) | `GET /labs/bench-setup-templates?q=`, `GET /labs/bench-setup-templates/{id}/check?bench_id=` |
| Equipment counts per category, kind, type, manufacturer, product model, department or group (lab operators) | `GET /labs/equipment/facets?dimension=` (`category_id`, `kind_id`, `type_id`, `manufacturer_id`, `product_model_id`, `department_id`, `group_id`) |
| Equipment by specification and free time (lab operators) | `POST /labs/equipment/actions/match`; specification names from `GET /labs/equipment/reference-data/specification-definitions` |

The chatbot has no rules of its own about overlaps, durations, approval or downtime. It asks the backend
(`actions/check`) and reports the backend's own problem messages and alternatives.

## Tools

Read tools: `get_booking_rules`, `search_lab_documents`, `read_lab_document`, `find_projects`, `find_available_benches`,
`list_my_bookings`, `get_booking_by_code`, `lab_overview`, `present_choices`.

Resource status tools (read only, every Labs role may use them): `check_resource_status` (a bench by name or
SKU, or the bench holding a named computer, sample or license), `resource_details`, `find_resources_by_status`
and `list_rooms`. `app/assistant/resources.py` turns dashboard data into plain views:

- Lifecycle, condition, current booking and computer activity stay separate fields. `free_right_now` is true
  only for an in-service, operational, unbooked bench whose computer is not in use or in maintenance.
- Other people are never named: a booking is "yours" or "someone else's" (unknown when the backend does not
  say), and only the user's own booking codes are shown. Remote-session users, client computers and IP
  addresses are dropped before anything reaches the model.
- The backend search does not cover equipment names, so when `q` finds nothing, `check_resource_status` looks
  through the benches with a computer (at most 3 pages of 100) for a matching computer, sample or license.

Equipment inventory tools, for lab coordinators and administrators (the backend answers 403 to anyone
else, and the model says the user's role cannot read the inventory):

- `find_equipment` lists up to 15 units with the total. Each unit shows its status, lifecycle, condition,
  category, kind, type, manufacturer, product model, serial number, location (bench, station, room,
  compartment, rack unit or note), open loan, calibration, warranty, owner, department and group.
  `app/assistant/equipment.py` builds these views.
- `count_equipment` gives the total for the same filters, optionally broken down by status, category,
  kind, type, manufacturer, product model, department or group. The facet endpoint gives the breakdowns. It
  has no status dimension, so a status breakdown counts each status with a one-row list call, in parallel.
- Category names are resolved to ids from the category facet, cached per connection. Kind, manufacturer,
  product model, serial number and name go into the backend's text search.

- `find_equipment_by_specs` answers "a 4-channel scope, at least 1 GHz, free on Friday"; see
  [Equipment by specification](#equipment-by-specification).

Proposal tools: `propose_new_booking`, `propose_booking_change`, `propose_cancellation`. Each one checks
the request with the backend. If the request can go ahead, the tool stores a `PendingAction` with a summary
built from backend data (bench and project names are looked up, never taken from the model) and a fresh
idempotency key. If not, it returns the problems and alternatives to the model.

Backend errors in a tool become a tool result that the model explains. A `401` ends the turn with
`SessionExpired`, which the transport turns into `auth_error TOKEN_EXPIRED`.

## Narrowing the context

`skills.py`, `knowledge_base.py` and `history.py` decide what the model sees. They are plain code: no extra model
call, no embedding service, and the same input always gives the same result.

**Tools.** Tools that only some questions need are grouped into skills: `status` (lists by status, bench details,
rooms, overview) and `equipment` (inventory and bench setup). All others are always offered. For each turn:

1. Skills whose LabMango permission the user lacks (`effective_permissions` in `GET /users/me`) are left out. This
   only spares the model a useless call; the backend still authorizes every request. If the backend reports no
   permissions, nothing is left out.
2. Words in the message turn skills on. The set is stored in the session and only grows until `/menu`, because a
   changed tool list restarts the provider's prompt cache. Until a message says what it is about, every permitted
   tool is offered.
3. A narrowed model also has `load_more_tools`. Calling it stops the run, and the engine starts the turn again with
   every permitted tool. This is safe because tools only read or propose. The calls of both runs count towards the
   turn's limits.

To add a tool to a skill, list it in `SKILL_TOOLS`; to teach the router a word, extend `_TOPICS` and add the
question to `QUESTIONS` in `tests/test_context.py`.

**Lab documents.** `search_lab_documents` takes key words. Documents up to 4,000 characters in total are returned
whole. Longer ones are split at their headings (PDFs at their pages) and ranked with BM25; the best 4 sections of at
most 1,500 characters are returned, or the document titles when none matches. See [Lab documents](#lab-documents).

**Names.** When no bench has the name the user typed, the tools add `did_you_mean` with similar names of benches in
service (the first 300, cached per connection). Names with other numbers are never suggested, and the model must
ask, not choose.

**Results.** Empty fields are left out of every tool result.

**History.** See "Sessions".

**A prompt that stays the same.** Tools, instructions and earlier messages do not change between model calls unless
a skill is added or the history is shortened. The provider's cache depends on it. So does Claude: it ties its
reasoning to the exact prompt before it, and may refuse a request that replays reasoning after a change. This is
why the current time is part of the question and not of the instructions, why the tools are fixed for a whole turn,
and why reasoning is removed from the history when a turn ends.

## The confirmation gate

`Conversation.handle` takes the pending action out of the session before anything else, so a proposal
applies only to the very next message:

- `Confirm` runs `actions.execute` with the stored idempotency key, then records the result in the model
  history.
- `Discard` or `Change details` answer without the model and record the exchange.
- Any other text goes to the model, and the proposal is gone.

The write runs in the engine, not in a tool. Nothing the model outputs can carry out a write.

## Time

The model reads and writes local wall-clock times (`2030-01-02T14:00`) in the user's zone, the IANA
`time_zone` from the auth frame. `Clock` turns these into offset-aware
RFC 3339 times for the API, and API times back into text like "Tue 16 Dec 14:00–16:00". The current time
is the first line of each question, added by the engine.

## Sessions

The key is `chatbot:session:{user_id}:{tab_id}`. It includes the authenticated user, so a tab id
alone never reaches another user's conversation. The state holds the model history, the skills in use, the
pending action and the last bot message, which is replayed on reconnect.

`history.fit` keeps the history within `HISTORY_MAX_TURNS` user turns and an estimated `HISTORY_MAX_TOKENS`. Over
the token budget, it first shortens the tool results of older turns to names, codes, ids, times and at most 5 rows,
then drops the oldest turns. It cuts only at user prompts, so tool calls stay paired, and well below the
limits, so the next turns leave the history unchanged.

A Redis lock (`SET NX PX` with a token-checked release)
lets only one turn run per session at a time, for example when a duplicated browser tab shares a tab id.

## Backend TLS

The backend's TLS certificate is verified. Use `LABMANGO_CA_BUNDLE` for a private certificate authority.

## Lab documents

`KnowledgeBase` reads Markdown, text, Word and PDF files from two folders: `KNOWLEDGE_DIR`, kept by whoever runs the
server, and `KNOWLEDGE_UPLOAD_DIR`, written by lab administrators. It reads them at startup. Each question to it
compares modification times and sizes, and reads only new and changed files, in a thread. A file that cannot be
used is skipped with a reason; it never stops the others. If a whole folder disappears, its last documents stay in
use. A `KNOWLEDGE_DIR` that does not exist, or an upload folder that is not writable, stops the start.

**Uploads** (`app/transport/documents.py`). The permission is checked before the body is read. The body goes to a hidden
file, at most 20 MB, and is read once; only if that works is it renamed over the target, so a broken file never
replaces a good one. Names with a path, control characters or a leading dot are refused. The log records who
uploaded or deleted what; there is no version history. The container runs one worker; several hosts would need a
shared volume.

- Every result names its document and its section or page, and the instructions tell the model to cite it, to answer
  only from the text, and to say when the documents do not cover a question. This is an instruction, not a check
  in code.
- `get_booking_rules` stays the authority for what LabMango enforces. The model gives that rule when a document differs.
- The search ignores accents and matches words, not meaning, so the model sends synonyms, in English and in the
  user's language.
- `read_lab_document` lists the documents, or returns one in parts of about 12,000 characters.
- Word files are read from their XML, because python-docx leaves out content controls and tracked insertions. Two
  documents with the same title get their file name added.
- There are no permissions per document: every user of the assistant can read all of them.

## Equipment by specification

`find_equipment_by_specs` calls LabMango's `POST /labs/equipment/actions/match`, which converts units, ranks,
and leaves out units that are on loan, reserved or down in the period. `app/assistant/specs.py` only turns the
user's words into that request:

- Specification and kind names become ids from the backend's lists, cached per connection. A name that fits
  nothing or several specifications is not guessed: the tool returns the possible names, most similar first.
  A kind name may fit up to five kinds ("oscilloscope"); each is searched and the results are merged.
- Near matches miss one required specification and are returned apart, each with what it misses. They are asked
  for only with two or more required specifications; with one, the backend's near matches are every unit.
- Without a period, availability is not checked, and the result says so.
- `1,000` is sent back to the model, because the backend reads a comma as the decimal point.

The bot does not reserve equipment.

## Bench setup

`equipment_for_bench_setup` answers "what can I put on this bench?". It finds the bench by name on the
dashboard, then calls `GET /labs/benches/{id}/equipment-candidates`. That endpoint applies the same rules
as an assignment (in service, placeable on a bench, not on loan, not on another bench). It sorts by how
close each unit rests to the bench and attaches warnings, so the model only relays at most 15 rows and the
total. With `include_with_problems`, broken, in-maintenance, calibration-overdue and reserved units are
listed too. The bot does not assign equipment. The backend design is in LabMango's
`core/labs/features/equipment/docs/bench-equipment-candidates.md`.

## Setup templates

A LabMango setup template lists the equipment a kind of set-up needs, for example "1 × DSOX1204G,
2 × power supply". `list_setup_templates` shows the templates. `check_setup_template` finds a template
by name and, when the user names one, a bench, then calls the backend check. The backend returns, per
line: units already on the bench, ready units to take (closest first, each unit counted once), units with
problems and how many are missing, plus whether the set-up can be done. The model only relays this. Coordinators
create and edit templates in LabMango (`/labs/bench-setup-templates`); the bot does not write them.

## Token usage and budget

`engine.py` asks `usage.py` before each agent run whether the user's and the lab's daily limits allow a turn;
if not, it answers without the model. The run gets `UsageLimits` (model calls, and tokens capped at what is
left of the user's day) and a `RunUsage` that pydantic-ai fills in as it goes, so a turn that fails or hits a
limit is still measured. After the run, a `TurnRecord` is added to Redis hashes per UTC day
(`chatbot:usage:<date>` and `chatbot:usage:<date>:user:<id>`), a sorted set of tokens per user
(`...:users`), and the newest 2000 latencies (`...:latency`). pydantic-ai counts cached input inside
`input_tokens`; the record stores uncached input, cache reads and cache writes separately and prices each.
`/usage/summary` and `python -m app.usage_report` read the same keys.
