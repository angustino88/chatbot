"""Async client for the LabMango REST API, acting as the signed-in user.

Every call forwards the user's own bearer token, so the backend applies that user's permissions and
object scope. Responses use the backend envelope (``{"data", "meta"}`` / ``{"error"}``); this client
unwraps it and raises :class:`ApiError` for every failure.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any, Literal
from urllib.parse import quote

import httpx

from .models import (
    AvailabilityResult,
    BenchEquipmentCandidate,
    BenchEquipmentCandidatePage,
    Booking,
    BookingCheck,
    BookingPage,
    BookingPolicy,
    CurrentUser,
    DashboardBench,
    DashboardBenchDetail,
    DashboardBenchPage,
    DashboardSummary,
    Equipment,
    EquipmentMatchResult,
    EquipmentPage,
    EquipmentStatusSummary,
    FacetCount,
    LabProject,
    NamedRef,
    ProjectOption,
    SetupCheck,
    SetupTemplate,
    SpecDefinition,
)

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """A failed LabMango call. ``code`` is the backend's stable error code (ERR-2)."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: list[dict[str, Any]] | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.details = details or []
        self.request_id = request_id

    @property
    def is_unauthorized(self) -> bool:
        return self.status == 401

    def describe(self) -> str:
        """Human-readable text: the message plus any field-level details."""
        parts = [self.message]
        for item in self.details:
            msg = item.get("message")
            if msg and msg not in parts:
                parts.append(msg)
        return " ".join(p.rstrip(".") + "." for p in parts if p)


class BackendUnavailable(ApiError):
    """The backend could not be reached or timed out."""

    def __init__(
        self, message: str = "The LabMango service is not reachable right now."
    ) -> None:
        super().__init__(503, "backend_unavailable", message)


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("LabMango requires offset-aware datetimes")
    return value.isoformat(timespec="seconds")


def _bool(value: bool) -> str:
    return "true" if value else "false"


class LabMangoClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        verify: bool | str = True,
        timeout: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
            verify=verify,
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> LabMangoClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # Transport ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Any:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        if params:
            params = {k: v for k, v in params.items() if v is not None}
        try:
            response = await self._http.request(
                method, path, params=params, json=json, headers=headers
            )
        except httpx.TimeoutException as exc:
            logger.warning("LabMango %s %s timed out: %s", method, path, exc)
            raise BackendUnavailable(
                "The LabMango service took too long to answer."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("LabMango %s %s failed: %s", method, path, exc)
            raise BackendUnavailable() from exc

        if response.status_code == 204:
            return None
        try:
            body = response.json()
        except ValueError:
            body = None

        if response.is_error:
            error = body.get("error") if isinstance(body, dict) else None
            if not isinstance(error, dict):
                error = {}
            exc = ApiError(
                status=response.status_code,
                code=str(error.get("code") or f"http_{response.status_code}"),
                message=str(
                    error.get("message") or "The LabMango service refused the request."
                ),
                details=error.get("details")
                if isinstance(error.get("details"), list)
                else [],
                request_id=error.get("request_id")
                or response.headers.get("X-Request-ID"),
            )
            log = logger.info if response.status_code < 500 else logger.error
            log(
                "LabMango %s %s -> %s %s (request %s)",
                method,
                path,
                exc.status,
                exc.code,
                exc.request_id,
            )
            raise exc
        if not isinstance(body, dict):
            raise ApiError(
                response.status_code,
                "invalid_response",
                "Unexpected response from LabMango.",
            )
        return body

    async def _data(self, method: str, path: str, **kwargs: Any) -> Any:
        body = await self._request(method, path, **kwargs)
        return body.get("data") if body else None

    # Users ----------------------------------------------------------------------

    async def me(self) -> CurrentUser:
        return CurrentUser.model_validate(await self._data("GET", "/users/me"))

    # Bench bookings ---------------------------------------------------------------

    async def booking_policy(self) -> BookingPolicy:
        return BookingPolicy.model_validate(
            await self._data("GET", "/labs/bench-bookings/policy")
        )

    async def list_my_bookings(
        self,
        *,
        ends_at_gte: datetime | None = None,
        starts_at_lt: datetime | None = None,
        q: str | None = None,
        ordering: str = "starts_at",
        page_size: int = 20,
    ) -> BookingPage:
        """The caller's own bookings that overlap the optional window ``[ends_at_gte, starts_at_lt)``.

        ``ends_at_gte`` keeps bookings that end at or after it; ``starts_at_lt`` keeps those that start before it.
        """
        body = await self._request(
            "GET",
            "/labs/bench-bookings",
            params={
                "view_side": "my_booking",
                "ends_at_gte": _iso(ends_at_gte) if ends_at_gte else None,
                "starts_at_lt": _iso(starts_at_lt) if starts_at_lt else None,
                "q": q or None,
                "ordering": ordering,
                "page_size": page_size,
            },
        )
        items = [Booking.model_validate(item) for item in body.get("data") or []]
        count = (body.get("meta") or {}).get("pagination", {}).get("count", len(items))
        return BookingPage(items=items, count=count)

    async def get_booking(self, booking_id: int) -> Booking:
        return Booking.model_validate(
            await self._data("GET", f"/labs/bench-bookings/{booking_id}")
        )

    async def get_booking_by_code(self, booking_code: str) -> Booking:
        path = f"/labs/bench-bookings/code/{quote(booking_code, safe='')}"
        return Booking.model_validate(await self._data("GET", path))

    async def check_booking(
        self,
        *,
        bench_id: int | None = None,
        starts_at: datetime | None = None,
        ends_at: datetime | None = None,
        project_id: int | None = None,
        booking_id: int | None = None,
        suggest_alternatives: bool = True,
    ) -> BookingCheck:
        """Preview a new booking or a change to ``booking_id``. Writes nothing."""
        payload: dict[str, Any] = {"suggest_alternatives": suggest_alternatives}
        if booking_id is not None:
            payload["booking_id"] = booking_id
        if bench_id is not None:
            payload["bench_id"] = bench_id
        if starts_at is not None:
            payload["starts_at"] = _iso(starts_at)
        if ends_at is not None:
            payload["ends_at"] = _iso(ends_at)
        if project_id is not None:
            payload["project_id"] = project_id
        data = await self._data(
            "POST", "/labs/bench-bookings/actions/check", json=payload
        )
        return BookingCheck.model_validate(data)

    async def create_booking(
        self,
        *,
        bench_id: int,
        starts_at: datetime,
        ends_at: datetime,
        project_id: int,
        reason: str,
        idempotency_key: str,
    ) -> Booking:
        data = await self._data(
            "POST",
            "/labs/bench-bookings",
            json={
                "bench_id": bench_id,
                "starts_at": _iso(starts_at),
                "ends_at": _iso(ends_at),
                "project_id": project_id,
                "reason": reason,
            },
            idempotency_key=idempotency_key,
        )
        return Booking.model_validate(data)

    async def update_booking(
        self, booking_id: int, changes: dict[str, Any], *, idempotency_key: str
    ) -> Booking:
        """PATCH a booking. ``changes`` may hold bench_id, starts_at, ends_at, project_id, reason."""
        body = {
            k: (_iso(v) if isinstance(v, datetime) else v) for k, v in changes.items()
        }
        data = await self._data(
            "PATCH",
            f"/labs/bench-bookings/{booking_id}",
            json=body,
            idempotency_key=idempotency_key,
        )
        return Booking.model_validate(data)

    async def cancel_booking(
        self, booking_id: int, *, reason: str | None, idempotency_key: str
    ) -> Booking:
        data = await self._data(
            "POST",
            f"/labs/bench-bookings/{booking_id}/actions/cancel",
            json={"reason": reason} if reason else {},
            idempotency_key=idempotency_key,
        )
        return Booking.model_validate(data)

    # Benches ----------------------------------------------------------------------

    async def bench_availability(
        self,
        *,
        starts_at: datetime,
        ends_at: datetime,
        q: str | None = None,
        bench_ids: list[int] | None = None,
        has_computing: bool | None = None,
        mode: Literal["fully_free", "any_free"] = "fully_free",
        free_minutes_min: int | None = None,
        limit: int = 10,
    ) -> AvailabilityResult:
        data = await self._data(
            "GET",
            "/labs/benches/availability",
            params={
                "starts_at": _iso(starts_at),
                "ends_at": _iso(ends_at),
                "q": q or None,
                "bench_id": ",".join(map(str, bench_ids)) if bench_ids else None,
                "has_computing": _bool(has_computing)
                if has_computing is not None
                else None,
                "mode": mode,
                "free_minutes_min": free_minutes_min if mode == "any_free" else None,
                "limit": limit,
            },
        )
        return AvailabilityResult.model_validate(data)

    # Projects -----------------------------------------------------------------------

    async def project_options(
        self, *, q: str | None = None, active_on: date | None = None
    ) -> list[ProjectOption]:
        data = await self._data(
            "GET",
            "/labs/lab-projects/options",
            params={
                "q": q or None,
                "active_on": active_on.isoformat() if active_on else None,
            },
        )
        return [ProjectOption.model_validate(item) for item in data or []]

    async def get_project(self, project_id: int) -> LabProject:
        return LabProject.model_validate(
            await self._data("GET", f"/labs/lab-projects/{project_id}")
        )

    # Dashboard ------------------------------------------------------------------------

    async def dashboard_summary(self) -> DashboardSummary:
        return DashboardSummary.model_validate(
            await self._data("GET", "/labs/dashboard/summary")
        )

    async def dashboard_benches(
        self,
        *,
        q: str | None = None,
        activity_status: str | None = None,
        condition: str | None = None,
        lifecycle_status: str | None = None,
        has_computing: bool | None = None,
        is_booked: bool | None = None,
        is_favorite: bool | None = None,
        location: int | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> DashboardBenchPage:
        """Benches with their live status: lifecycle, condition, current booking, computer activity."""
        body = await self._request(
            "GET",
            "/labs/dashboard",
            params={
                "q": q or None,
                "activity_status": activity_status,
                "condition": condition,
                "lifecycle_status": lifecycle_status,
                "has_computing": _bool(has_computing)
                if has_computing is not None
                else None,
                "is_booked": _bool(is_booked) if is_booked is not None else None,
                "is_favorite": _bool(is_favorite) if is_favorite is not None else None,
                "location": location,
                "page": page,
                "page_size": page_size,
            },
        )
        items = [DashboardBench.model_validate(item) for item in body.get("data") or []]
        count = (body.get("meta") or {}).get("pagination", {}).get("count", len(items))
        return DashboardBenchPage(items=items, count=count)

    async def dashboard_bench(self, bench_id: int) -> DashboardBenchDetail:
        """One bench's status with its equipment and upcoming bookings."""
        return DashboardBenchDetail.model_validate(
            await self._data("GET", f"/labs/dashboard/benches/{bench_id}")
        )

    async def dashboard_rooms(self) -> list[NamedRef]:
        data = await self._data(
            "GET", "/labs/dashboard/rooms", params={"page_size": 100}
        )
        return [NamedRef.model_validate(item) for item in data or []]

    # Equipment (lab operators) ----------------------------------------------------------

    @staticmethod
    def _equipment_filters(filters: dict[str, Any]) -> dict[str, Any]:
        """Query parameters for the equipment filters: lists become comma-separated, booleans text."""
        params: dict[str, Any] = {}
        for key, value in filters.items():
            if value is None or value == [] or value == "":
                continue
            if isinstance(value, bool):
                params[key] = _bool(value)
            elif isinstance(value, (list, tuple, set)):
                params[key] = ",".join(map(str, value))
            else:
                params[key] = value
        return params

    async def list_equipment(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        ordering: str = "name",
        **filters: Any,
    ) -> EquipmentPage:
        """Equipment units. Filters: q, category_id, kind_id, type_id, manufacturer_id, product_model_id,
        status, lifecycle_state, condition, assigned, on_loan, loan_overdue (see ``openapi/labs-equipment.yml``)."""
        body = await self._request(
            "GET",
            "/labs/equipment",
            params={
                **self._equipment_filters(filters),
                "ordering": ordering,
                "page": page,
                "page_size": page_size,
            },
        )
        items = [Equipment.model_validate(item) for item in body.get("data") or []]
        count = (body.get("meta") or {}).get("pagination", {}).get("count", len(items))
        return EquipmentPage(items=items, count=count)

    async def equipment_facets(
        self, dimension: str, *, page_size: int = 100, **filters: Any
    ) -> tuple[list[FacetCount], int]:
        """Counts of units per value of ``dimension`` among the units matching ``filters``.

        Returns the counts on the first page and the number of distinct values."""
        body = await self._request(
            "GET",
            "/labs/equipment/facets",
            params={
                **self._equipment_filters(filters),
                "dimension": dimension,
                "page_size": page_size,
            },
        )
        rows = [FacetCount.model_validate(item) for item in body.get("data") or []]
        count = (body.get("meta") or {}).get("pagination", {}).get("count", len(rows))
        return rows, count

    async def equipment_status_summary(
        self, *, category: int | None = None
    ) -> EquipmentStatusSummary:
        return EquipmentStatusSummary.model_validate(
            await self._data(
                "GET",
                "/labs/equipment/status-summary",
                params={"category_id": category},
            )
        )

    async def bench_equipment_candidates(
        self,
        bench_id: int,
        *,
        readiness: Literal["ready", "all"] = "ready",
        near: Literal["station", "room"] | None = None,
        q: str | None = None,
        category: list[int] | None = None,
        page_size: int = 15,
    ) -> BenchEquipmentCandidatePage:
        """Units that can be set up on the bench now, closest first. The backend applies the
        assignment rules; see ``core/labs/features/equipment/docs/bench-equipment-candidates.md``."""
        body = await self._request(
            "GET",
            f"/labs/benches/{bench_id}/equipment-candidates",
            params=self._equipment_filters(
                {
                    "readiness": readiness,
                    "near": near,
                    "q": q,
                    "category": category,
                    "page_size": page_size,
                }
            ),
        )
        items = [
            BenchEquipmentCandidate.model_validate(i) for i in body.get("data") or []
        ]
        count = (body.get("meta") or {}).get("pagination", {}).get("count", len(items))
        return BenchEquipmentCandidatePage(items=items, count=count)

    async def spec_definitions(
        self, *, page: int = 1, page_size: int = 100
    ) -> tuple[list[SpecDefinition], int]:
        """Specifications in use, and how many there are."""
        body = await self._request(
            "GET",
            "/labs/equipment/reference-data/specification-definitions",
            params={"is_active": "true", "page": page, "page_size": page_size},
        )
        items = [SpecDefinition.model_validate(i) for i in body.get("data") or []]
        return items, (body.get("meta") or {}).get("pagination", {}).get(
            "count", len(items)
        )

    async def match_equipment(
        self,
        *,
        requirements: list[dict[str, Any]],
        available_from: datetime | None = None,
        available_until: datetime | None = None,
        include_near_matches: bool = False,
        limit: int = 15,
        **ids: int | None,
    ) -> EquipmentMatchResult:
        """Units in service that meet specifications, best first. Reads only; POST because of its body.

        ``ids``: ``kind_id``, ``category_id``, ``room_id``. With a window, units on loan, reserved or down in it
        are left out. The backend's near matches miss one required specification, so with only one required they
        are every unit: ask for them with two or more.
        """
        body: dict[str, Any] = {
            "requirements": requirements,
            "include_near_matches": include_near_matches,
            "limit": limit,
            **{k: v for k, v in ids.items() if v is not None},
        }
        if available_from and available_until:
            body["available_from"] = available_from.isoformat()
            body["available_until"] = available_until.isoformat()
        return EquipmentMatchResult.model_validate(
            await self._data("POST", "/labs/equipment/actions/match", json=body)
        )

    async def setup_templates(
        self, *, q: str | None = None, page_size: int = 20
    ) -> tuple[list[SetupTemplate], int]:
        """Active bench setup templates whose name contains ``q``, and how many there are."""
        body = await self._request(
            "GET",
            "/labs/bench-setup-templates",
            params={"q": q or None, "is_active": "true", "page_size": page_size},
        )
        items = [SetupTemplate.model_validate(item) for item in body.get("data") or []]
        return items, (body.get("meta") or {}).get("pagination", {}).get(
            "count", len(items)
        )

    async def check_setup_template(
        self, template_id: int, *, bench_id: int | None = None
    ) -> SetupCheck:
        """Per line: on the bench, ready units to add (closest first), units with problems, what is missing."""
        return SetupCheck.model_validate(
            await self._data(
                "GET",
                f"/labs/bench-setup-templates/{template_id}/check",
                params={"bench_id": bench_id},
            )
        )
