"""Admin API for refunds that wait for a person's approval.

GET  /api/approvals                       list refunds (pending by default)
POST /api/approvals/{refund_id}/approve   approve, then resume the paused conversation
POST /api/approvals/{refund_id}/reject    reject, then resume the paused conversation

Requests need `Authorization: Bearer <ADMIN_TOKEN>` when ADMIN_TOKEN is set.
"""

import logging
import secrets
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query
from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from resolve.accounts import service
from resolve.accounts.models import Refund, money
from resolve.accounts.repository import AccountRepository, get_account_repository
from resolve.agent import get_agent
from resolve.config import get_settings
from resolve.observability import flush_traces, run_config
from resolve.routes.chat import pending_approvals

logger = logging.getLogger(__name__)


def require_admin(authorization: Annotated[str | None, Header()] = None) -> None:
    settings = get_settings()
    token = settings.admin_token
    # In demo mode visitors approve the refunds they ask for; all the data is seed data.
    if not token or settings.demo_mode:
        return
    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(supplied, token):
        raise HTTPException(status_code=401, detail="Admin token required.")


router = APIRouter(prefix="/api/approvals", dependencies=[Depends(require_admin)])
Repository = Annotated[AccountRepository, Depends(get_account_repository)]
Agent = Annotated[CompiledStateGraph, Depends(get_agent)]
RefundId = Annotated[str, Path(pattern=r"^R-[A-Z0-9]{8}$")]


class Approval(BaseModel):
    refund_id: str
    order_id: str
    order_description: str | None
    customer_name: str | None
    customer_email: str | None
    amount: str
    amount_cents: int
    reason: str
    status: Literal["pending_approval", "approved", "rejected"]
    requested_at: datetime
    decided_at: datetime | None
    decided_by: str | None
    note: str | None
    thread_id: str | None


class Decision(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    note: str | None = Field(default=None, max_length=500)


class DecisionResult(BaseModel):
    approval: Approval
    # True when a paused conversation was resumed; `reply` is what the customer now sees.
    resumed: bool
    reply: str | None = None


async def _to_approval(repo: AccountRepository, refund: Refund) -> Approval:
    order = await repo.get_order(refund.order_id)
    customer = await repo.get_customer(refund.customer_id)
    return Approval(
        refund_id=refund.id,
        order_id=refund.order_id,
        order_description=order.description if order else None,
        customer_name=customer.name if customer else None,
        customer_email=customer.email if customer else None,
        amount=money(refund.amount_cents),
        amount_cents=refund.amount_cents,
        reason=refund.reason,
        status=refund.status,
        requested_at=refund.requested_at,
        decided_at=refund.decided_at,
        decided_by=refund.decided_by,
        note=refund.note,
        thread_id=refund.thread_id,
    )


@router.get("")
async def list_approvals(
    repo: Repository,
    status: Annotated[
        Literal["pending_approval", "approved", "rejected", "all"], Query()
    ] = "pending_approval",
) -> list[Approval]:
    refunds = await repo.list_refunds(None if status == "all" else status)
    return [await _to_approval(repo, refund) for refund in refunds]


async def _decide(
    refund_id: str, approved: bool, decision: Decision, repo: AccountRepository,
    agent: CompiledStateGraph,
) -> DecisionResult:
    refund = await repo.get_refund(refund_id)
    if refund is None:
        raise HTTPException(status_code=404, detail="Refund not found.")
    if refund.status != "pending_approval":
        raise HTTPException(status_code=409, detail=f"Refund is already {refund.status}.")

    resume = {"approved": approved, "reviewer": decision.reviewer, "note": decision.note}
    if refund.thread_id:
        config = run_config(refund.thread_id)
        snapshot = await agent.aget_state(config)
        if any(p.get("refund_id") == refund.id for p in pending_approvals(snapshot)):
            try:
                state = await agent.ainvoke(Command(resume=resume), config)
            finally:
                flush_traces()
            last = state["messages"][-1]
            reply = str(last.text) if isinstance(last, AIMessage) and last.text else None
            refund = await repo.get_refund(refund.id)
            return DecisionResult(approval=await _to_approval(repo, refund), resumed=True,
                                  reply=reply)

    # No paused conversation to resume (for example, requested over MCP): just record it.
    await service.apply_refund_decision(repo, refund.id, approved, decision.reviewer, decision.note)
    refund = await repo.get_refund(refund.id)
    return DecisionResult(approval=await _to_approval(repo, refund), resumed=False)


@router.post("/{refund_id}/approve")
async def approve(
    refund_id: RefundId, decision: Decision, repo: Repository, agent: Agent
) -> DecisionResult:
    return await _decide(refund_id, True, decision, repo, agent)


@router.post("/{refund_id}/reject")
async def reject(
    refund_id: RefundId, decision: Decision, repo: Repository, agent: Agent
) -> DecisionResult:
    return await _decide(refund_id, False, decision, repo, agent)
