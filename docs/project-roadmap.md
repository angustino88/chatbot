# Project Roadmap

## Current State (v0.1.0)

The Lab Booking Chatbot is at v0.1.0 — a functional MVP delivering the core booking management flows via WebSocket chat.

### Completed
- [x] WebSocket server with JWT authentication and session resumption
- [x] Booking creation with NL extraction, availability check, and slot recommendation
- [x] Booking update and cancellation with confirmation flows
- [x] Booking list with redirect-to-action
- [x] Policy Q&A (stateless LLM)
- [x] Small talk and navigation menu
- [x] Lab status / availability query
- [x] Conversation stack with interrupt/resume (up to 2 paused contexts)
- [x] Outbox pattern for undelivered message replay on reconnect
- [x] Heartbeat racing for dead connection detection
- [x] Redis-backed session persistence
- [x] Multi-stage Docker build with non-root user
- [x] Nginx reverse proxy (dev + prod configs)

---

## Short-Term (v0.2.x)

### v0.2.0 — Observability & Reliability
- [ ] Structured JSON logging (replace plain text logs)
- [ ] Request ID propagation across all log entries per WebSocket session
- [ ] Health check enhancement: include Redis connectivity status in response body
- [ ] Metrics endpoint (Prometheus-compatible) for message count, latency, active sessions
- [ ] Graceful LLM fallback: if the configured provider is unavailable, return a user-friendly message instead of crashing

### v0.2.1 — Developer Experience
- [ ] OpenAPI spec for REST endpoints (`/health`, `/session/{tab_id}`)
- [ ] Local development documentation for connecting a frontend to the WS endpoint
- [ ] Expand test coverage for edge cases: expired JWT, Redis outage simulation, malformed messages
- [ ] CI pipeline (GitHub Actions or equivalent): lint → test → build Docker image

---

## Medium-Term (v0.3.x)

### v0.3.0 — Enhanced Booking Intelligence
- [ ] Recurring booking support ("book every Monday 2–4pm for 4 weeks")
- [ ] Smart conflict notification: proactively surface upcoming conflicts during create flow
- [ ] Equipment filter support ("book a PCR machine in Lab A")
- [ ] Duration suggestions based on historical booking patterns (optional LLM feature)

### v0.3.1 — Multi-language Support
- [ ] Detect user language from message content (Vietnamese, English, German)
- [ ] Route to language-appropriate prompt templates
- [ ] Localize date/time formats in bot responses

### v0.3.2 — Admin Capabilities
- [ ] View bookings on behalf of other users (admin role check from JWT)
- [ ] Bulk cancellation of a user's bookings
- [ ] Announce lab downtime via broadcast message

---

## Long-Term (v1.x)

### v1.0.0 — Production Hardening
- [ ] Rate limiting per `user_id` (prevent LLM abuse)
- [ ] Audit log: persist all booking actions with user/timestamp
- [ ] WebSocket connection scaling: Redis Pub/Sub for multi-instance deployments
- [x] Configurable OpenAI-compatible model and provider
- [ ] Performance benchmarking suite with defined SLOs

### v1.1.0 — Integrations
- [ ] Calendar export (ICS format) for confirmed bookings
- [ ] Email confirmation after booking creation/cancellation
- [ ] Webhook notifications to external systems on booking events

---

## Known Limitations

| Limitation | Impact | Mitigation |
|-----------|--------|-----------|
| Single-instance deployment (no horizontal scale) | High load causes queuing at single server | Acceptable for current user volume |
| JWT validated via upstream API on every connection | Extra latency on reconnect | Mitigated by short auth response time |
| Max 2 paused conversation contexts | Edge case: 3+ simultaneous intent switches | Users are guided to abandon before starting a 3rd flow |
| Lab data cache TTL of 5 min | Stale data window | Acceptable; labs don't change frequently |
| No session migration across devices | User must use same tab/browser | By design (tab_id in sessionStorage) |

---

## Contribution Notes

- Follow the conventions in [code-standards.md](./code-standards.md)
- All new capabilities must implement `CapabilityHandler` and register in `dependencies.py`
- New env vars must be added to `app/config/settings.py` with `Field(...)` + description
- Tests required before merging any capability changes
- Update this roadmap when completing items or adding new planned work
