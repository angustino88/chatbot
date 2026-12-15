from datetime import datetime, timedelta
from typing import List, Optional
from app.config.client import BookingApiClient
from app.utils.timezone import server_now_naive
from app.schemas import (
    TimeSlot,
    FreeSlotQuery,
    NearestSlotQuery,
    BookingRequest,
    BookingUpdateRequest,
    AvailabilityCheckRequest,
    BookingResult,
    UserBookingItem,
)


class BookingService:
    def __init__(self, client: BookingApiClient) -> None:
        self._client = client

    async def get_booking_calendar(self, lab_id: int) -> List[TimeSlot]:
        """Fetch all booked time slots for a specific lab."""
        params = {
            "lab_id": lab_id,
            "view_side": "booking_calendar",
        }
        response = await self._client.get("/labs/lab-bookings", params=params)
        bookings = response.get("data", [])

        slots: List[TimeSlot] = []
        for booking in bookings:
            from_time = booking.get("from_date_time")
            to_time = booking.get("to_date_time")
            if from_time and to_time:
                slots.append(
                    TimeSlot(
                        start=datetime.fromisoformat(from_time),
                        end=datetime.fromisoformat(to_time),
                    )
                )

        return slots

    async def get_free_slots(self, query: FreeSlotQuery) -> List[TimeSlot]:
        """Find all available time slots for a lab within a date range."""
        taken_slots = await self.get_booking_calendar(query.lab_id)
        sorted_slots = sorted(taken_slots, key=lambda x: x.start)

        relevant_slots = [
            slot
            for slot in sorted_slots
            if slot.start < query.end and slot.end > query.start
        ]

        free_slots: List[TimeSlot] = []
        current_time = query.start

        for slot in relevant_slots:
            if current_time < slot.start:
                free_slots.append(TimeSlot(start=current_time, end=slot.start))

            if slot.end > current_time:
                current_time = slot.end

        if current_time < query.end:
            free_slots.append(TimeSlot(start=current_time, end=query.end))

        return free_slots

    async def check_booking_availability(
        self, request: AvailabilityCheckRequest
    ) -> bool:
        """Check if a lab is available for booking at the requested time."""
        taken_slots = await self.get_booking_calendar(request.lab_id)

        for slot in taken_slots:
            if request.start < slot.end and request.end > slot.start:
                return False

        return True

    async def create_booking(self, request: BookingRequest) -> BookingResult:
        """Create a new lab booking."""
        response = await self._client.post(
            "/labs/lab-bookings", data=request.model_dump(mode="json")
        )
        payload = response.get("data", response)
        return BookingResult(**payload)

    async def update_booking(
        self, booking_id: int, request: BookingUpdateRequest
    ) -> BookingResult:
        """Update an existing lab booking with only the provided fields."""
        response = await self._client.put(
            f"/labs/lab-bookings/{booking_id}",
            data=request.model_dump(mode="json", exclude_unset=True),
        )
        payload = response.get("data", response)
        return BookingResult(**payload)

    async def cancel_booking(self, booking_id: int) -> None:
        """Cancel an existing lab booking."""
        await self._client.put(
            f"/labs/lab-bookings/{booking_id}",
            data={"status": "cancel"},
        )

    async def check_availability_excluding_slot(
        self,
        lab_id: int,
        start: datetime,
        end: datetime,
        excl_start: Optional[datetime],
        excl_end: Optional[datetime],
    ) -> bool:
        """Check availability, skipping the booking's own original slot."""
        taken_slots = await self.get_booking_calendar(lab_id)
        for slot in taken_slots:
            if (
                excl_start
                and excl_end
                and slot.start == excl_start
                and slot.end == excl_end
            ):
                continue
            if start < slot.end and end > slot.start:
                return False
        return True

    async def get_user_bookings(self) -> List[UserBookingItem]:
        """Fetch the current user's future bookings, sorted soonest first."""
        current_user = await self._client.get_current_user()
        current_user_id = current_user.get("id")

        params = {
            "view_side": "my_booking",
            "page_size": 100,
            "_sort[]": "id",
            "_order[]": "desc",
        }
        response = await self._client.get("/labs/lab-bookings", params=params)
        bookings = response.get("data", [])

        now = server_now_naive()
        result: List[UserBookingItem] = []
        for raw in bookings:
            item = UserBookingItem(**raw)
            if item.creator_id != current_user_id:
                continue
            if item.from_date_time <= now:
                continue
            result.append(item)

        result.sort(key=lambda b: b.from_date_time)
        return result

    async def get_past_bookings(self, limit: int = 5) -> List[UserBookingItem]:
        """Fetch the current user's past bookings, most recent first, capped at limit."""
        current_user = await self._client.get_current_user()
        current_user_id = current_user.get("id")

        params = {
            "view_side": "my_booking",
            "page_size": 100,
            "_sort[]": "id",
            "_order[]": "desc",
        }
        response = await self._client.get("/labs/lab-bookings", params=params)
        bookings = response.get("data", [])

        now = server_now_naive()
        result: List[UserBookingItem] = []
        for raw in bookings:
            item = UserBookingItem(**raw)
            if item.creator_id != current_user_id:
                continue
            if item.from_date_time > now:
                continue
            result.append(item)

        result.sort(key=lambda b: b.from_date_time, reverse=True)
        return result[:limit]

    async def find_nearest_slots(self, query: NearestSlotQuery) -> List[TimeSlot]:
        """
        Find the nearest available time slots that match the requested duration.
        Only returns future slots, sorted by closeness to requested start time.
        """
        current_time = server_now_naive()

        search_start_date = max(
            current_time,
            query.requested_start.replace(hour=0, minute=0, second=0, microsecond=0),
        )
        search_end_date = search_start_date + timedelta(days=query.search_days)

        free_slot_query = FreeSlotQuery(
            lab_id=query.lab_id,
            start=search_start_date,
            end=search_end_date,
        )
        all_free_slots = await self.get_free_slots(free_slot_query)

        viable_slots: List[TimeSlot] = []
        for slot in all_free_slots:
            slot_duration = slot.end - slot.start

            if slot_duration >= query.duration:
                earliest_possible = max(current_time, slot.start)
                latest_possible = slot.end - query.duration

                if earliest_possible > latest_possible:
                    continue

                optimal_start = max(
                    earliest_possible, min(query.requested_start, latest_possible)
                )
                optimal_end = optimal_start + query.duration

                viable_slots.append(TimeSlot(start=optimal_start, end=optimal_end))

        viable_slots.sort(
            key=lambda slot: abs((slot.start - query.requested_start).total_seconds())
        )

        return viable_slots[: query.max_results]
