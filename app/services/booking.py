"""Interview booking: validate a draft collected over several turns, then store it.

The LLM only *extracts* fields from what the user wrote. Everything that must be right (email format,
real calendar date, not in the past, 24h time) is checked here in code, and the replies asking for
missing details are templates, so the bot never invents or confirms a booking that wasn't stored.
"""

import datetime as dt
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

from pydantic import BaseModel, EmailStr, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Booking
from app.services.memory import BookingDraft

FIELD_LABELS = {
    "name": "your full name",
    "email": "your email address",
    "date": "the date",
    "time": "the time",
}


class BookingRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    date: dt.date
    time: dt.time


@dataclass
class DraftCheck:
    request: BookingRequest | None
    missing: list[str] = field(default_factory=list)
    problems: dict[str, str] = field(default_factory=dict)


class BookingService:
    def __init__(self, timezone: str) -> None:
        self._tz = ZoneInfo(timezone)

    def now(self) -> dt.datetime:
        return dt.datetime.now(self._tz)

    def check(self, draft: BookingDraft) -> DraftCheck:
        """Which fields are missing or invalid; a BookingRequest only if everything is valid."""
        values = draft.model_dump()
        missing = [k for k in FIELD_LABELS if not values.get(k)]
        problems: dict[str, str] = {}
        parsed: dict[str, object] = {}
        for key in FIELD_LABELS:
            if key in missing:
                continue
            try:
                partial = BookingRequest.model_validate(
                    {
                        "name": "xx",
                        "email": "a@example.com",
                        "date": "2100-01-01",
                        "time": "10:00",
                        key: values[key],
                    }
                )
                parsed[key] = getattr(partial, key)
            except ValidationError:
                problems[key] = f"'{values[key]}' doesn't look like a valid {key}"
        if "date" in parsed and "time" in parsed and not problems:
            when = dt.datetime.combine(parsed["date"], parsed["time"], tzinfo=self._tz)  # type: ignore[arg-type]
            if when <= self.now():
                problems["date"] = f"{parsed['date']} {parsed['time']} is in the past"
        if missing or problems:
            return DraftCheck(request=None, missing=missing, problems=problems)
        return DraftCheck(request=BookingRequest.model_validate(values))

    @staticmethod
    def without_invalid(draft: BookingDraft, check: DraftCheck) -> BookingDraft:
        """Drop invalid fields so the user is asked for them again."""
        return draft.model_copy(update=dict.fromkeys(check.problems))

    @staticmethod
    def save(session: Session, session_id: str, request: BookingRequest) -> Booking:
        booking = Booking(
            session_id=session_id,
            name=request.name.strip(),
            email=str(request.email).lower(),
            date=request.date,
            time=request.time,
        )
        session.add(booking)
        session.commit()
        session.refresh(booking)
        return booking

    @staticmethod
    def list_all(session: Session) -> list[Booking]:
        return list(session.scalars(select(Booking).order_by(Booking.date, Booking.time)))


def ask_for_details(check: DraftCheck) -> str:
    parts: list[str] = []
    if check.problems:
        parts.append("Sorry, " + "; ".join(check.problems.values()) + ".")
    needed = list(dict.fromkeys([*check.problems, *check.missing]))
    labels = [FIELD_LABELS[k] for k in needed]
    if labels:
        listing = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
        parts.append(f"To book your interview, please share {listing}.")
    return " ".join(parts)


def confirmation(booking: Booking) -> str:
    return (
        f"Your interview is booked, {booking.name}: {booking.date:%A, %d %B %Y} at {booking.time:%H:%M}. "
        f"Reference #{booking.id}. We will contact you at {booking.email}."
    )
