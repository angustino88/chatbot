# Architecture (v2)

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
| `app/assistant` | The agent, its instructions and tools (`agent.py`), the per-turn dependencies (`deps.py`), pending write actions (`actions.py`) and the user's time zone (`clock.py`). |
| `app/conversation` | The turn engine (`engine.py`) and session persistence (`store.py`, Redis or in-memory). |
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

The chatbot has no rules of its own about overlaps, durations, approval or downtime. It asks the backend
(`actions/check`) and reports the backend's own problem messages and alternatives.

## Tools

Read tools: `get_booking_rules`, `read_lab_guidelines`, `find_projects`, `find_available_benches`,
`list_my_bookings`, `get_booking_by_code`, `lab_overview`, `present_choices`.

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

The model reads and writes local wall-clock times (`2030-01-02T14:00`) in the user's zone. The zone is the
`time_zone` from the auth frame, or else `utc_offset_minutes`. `Clock` turns these into offset-aware
RFC 3339 times for the API, and API times back into text like "Tue 16 Dec 14:00–16:00". The current time
is part of the instructions, which are rebuilt on every turn and never stored in history.

## Sessions

The key is `chatbot:v2:session:{user_id}:{tab_id}`. It includes the authenticated user, so a tab id
alone never reaches another user's conversation. The state holds the model history (trimmed to
`HISTORY_MAX_TURNS` user turns, cut only at user prompts so tool calls stay paired), the pending action and
the last bot message, which is replayed on reconnect. A Redis lock (`SET NX PX` with a token-checked release)
lets only one turn run per session at a time, for example when a duplicated browser tab shares a tab id.

## Changes from v1

- Removed: the 4-level intent router, conversation stack, per-capability state machines, the separate
  extraction and recommendation agents, client-side slot arithmetic, fuzzy lab-name matching and the
  unauthenticated `GET/DELETE /sessions` and `/llm-stats` endpoints.
- Backend TLS verification is on by default (`LABMANGO_TLS_VERIFY`, `LABMANGO_CA_BUNDLE`). v1 turned it off.
- `BOOKING_API_BASE_URL` is still read as an alias of `LABMANGO_API_URL`.
- The WebSocket protocol is unchanged, apart from the new optional `time_zone` in the auth frame.
