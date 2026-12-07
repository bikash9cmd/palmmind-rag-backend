"""FastAPI dependencies."""

from collections.abc import Iterator
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.container import Container


def get_container(request: Request) -> Container:
    return cast(Container, request.app.state.container)


def get_db(container: Annotated[Container, Depends(get_container)]) -> Iterator[Session]:
    with container.session_factory() as session:
        yield session


ContainerDep = Annotated[Container, Depends(get_container)]
DbDep = Annotated[Session, Depends(get_db)]
