"""GET /api/admin/metrics?days=14   numbers for the admin dashboard (admin token required)"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from langgraph.store.base import BaseStore

from resolve import metrics
from resolve.memory import get_store
from resolve.routes.approvals import require_admin

router = APIRouter(prefix="/api/admin", dependencies=[Depends(require_admin)])


@router.get("/metrics")
async def get_metrics(
    store: Annotated[BaseStore, Depends(get_store)],
    days: Annotated[int, Query(ge=1, le=90)] = 14,
) -> dict[str, Any]:
    return await metrics.dashboard(store, days)
