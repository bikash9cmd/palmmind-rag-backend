"""Stored interview bookings (created through the chat API)."""

from fastapi import APIRouter

from app.api.deps import ContainerDep, DbDep
from app.schemas.api import BookingOut

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.get("", response_model=list[BookingOut])
def list_bookings(container: ContainerDep, db: DbDep) -> list[BookingOut]:
    return [BookingOut.model_validate(b) for b in container.bookings.list_all(db)]
