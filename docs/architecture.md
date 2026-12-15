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
| `app/assistant` | The agent, its instructions and tools (`agent.py`), the chat model for the configured provider (`llm.py`), the per-turn dependencies (`deps.py`), pending write actions (`actions.py`) and the user's time zone (`clock.py`). |
| `app/conversation` | The turn engine (`engine.py`), session persistence (`store.py`, Redis or in-memory), and token measurement and budget (`usage.py`). |
| `app/transport` | WebSocket protocol models, the connection loop, and the `Services` container built at startup. |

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
| Equipment units with properties, location, loan and calibration (lab operators) | `GET /labs/equipment` (filters: `q`, `category`, `status`, `condition`, `lifecycle_state`, `on_loan`, `loan_overdue`, `assigned`) |
| Equipment that can be set up on a bench, closest first, with warnings (lab operators) | `GET /labs/benches/{id}/equipment-candidates` (filters: `readiness`, `near`, `q`, `category`) |
| Bench setup templates and their check (lab operators) | `GET /labs/bench-setup-templates?q=`, `GET /labs/bench-setup-templates/{id}/check?bench_id=` |
| Equipment counts per category, kind, type, manufacturer, product model, department or group (lab operators) | `GET /labs/equipment/facets?dimension=` |

The chatbot has no rules of its own about overlaps, durations, approval or downtime. It asks the backend
(`actions/check`) and reports the backend's own problem messages and alternatives.

## Tools

Read tools: `get_booking_rules`, `read_lab_guidelines`, `find_projects`, `find_available_benches`,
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

Proposal tools: `propose_new_booking`, `propose_booking_change`, `propose_cancellation`. Each one checks
the request with the backend. If the request can go ahead, the tool stores a `PendingAction` with a summary
built from backend data (bench and project names are looked up, never taken from the model) and a fresh
idempotency key. If not, it returns the problems and alternatives to the model.

Backend errors in a tool become a tool result that the model explains. A `401` ends the turn with
`SessionExpired`, which the transport turns into `auth_error TOKEN_EXPIRED`.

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
is part of the instructions, which are rebuilt on every turn and never stored in history.

## Sessions

The key is `chatbot:session:{user_id}:{tab_id}`. It includes the authenticated user, so a tab id
alone never reaches another user's conversation. The state holds the model history (trimmed to
`HISTORY_MAX_TURNS` user turns, cut only at user prompts so tool calls stay paired), the pending action and
the last bot message, which is replayed on reconnect. A Redis lock (`SET NX PX` with a token-checked release)
lets only one turn run per session at a time, for example when a duplicated browser tab shares a tab id.

## Backend TLS

The backend's TLS certificate is verified. Use `LABMANGO_CA_BUNDLE` for a private certificate authority.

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
