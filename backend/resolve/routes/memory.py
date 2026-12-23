"""What Resolve remembers about a customer across conversations.

GET    /api/users/{user_id}/memory   show it
DELETE /api/users/{user_id}/memory   forget it
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path
from langgraph.store.base import BaseStore
from pydantic import BaseModel

from resolve import memory
from resolve.memory import get_store

router = APIRouter(prefix="/api/users")
Store = Annotated[BaseStore, Depends(get_store)]
UserId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{8,64}$")]


class Memory(BaseModel):
    profile: dict[str, str] | None
    history: list[dict[str, Any]]


@router.get("/{user_id}/memory")
async def get_memory(user_id: UserId, store: Store) -> Memory:
    return Memory(**await memory.load(store, user_id))


@router.delete("/{user_id}/memory", status_code=204)
async def delete_memory(user_id: UserId, store: Store) -> None:
    await memory.forget(store, user_id)
