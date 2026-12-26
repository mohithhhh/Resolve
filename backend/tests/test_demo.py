import asyncio

from resolve.accounts.repository import InMemoryAccountRepository
from resolve.accounts.service import refund_needing_approval
from resolve.config import get_settings
from resolve.demo import ALSO_TRY, PERSONAS
from resolve.guardrails.injection import KeywordInjectionDetector
from resolve.guardrails.pii import redact_sensitive
from tests.fakes import scripted


def enable(monkeypatch, demo=True, token="s3cret-token"):
    monkeypatch.setenv("DEMO_MODE", "true" if demo else "false")
    monkeypatch.setenv("ADMIN_TOKEN", token)
    get_settings.cache_clear()


def test_demo_is_off_by_default(make_client):
    client = make_client(scripted())
    assert client.get("/api/demo").json() == {"enabled": False, "personas": [], "also_try": []}


def test_demo_lists_personas_and_opens_the_admin_pages(make_client, monkeypatch):
    enable(monkeypatch)
    client = make_client(scripted())
    data = client.get("/api/demo").json()
    assert data["enabled"] and len(data["personas"]) == len(PERSONAS)
    assert data["personas"][0]["email"] == "ava@acme.test" and data["personas"][0]["tries"]
    assert client.get("/api/approvals").status_code == 200
    assert client.get("/api/admin/metrics").status_code == 200


def test_admin_pages_stay_locked_outside_demo_mode(make_client, monkeypatch):
    enable(monkeypatch, demo=False)
    client = make_client(scripted())
    assert client.get("/api/approvals").status_code == 401


def test_personas_match_the_seed_data():
    repo = InMemoryAccountRepository()
    for persona in PERSONAS:
        customer = asyncio.run(repo.get_customer_by_email(persona.email))
        assert customer is not None and customer.name == persona.name
    # Ava's refund needs a person; Dana's order is outside the refund window.
    ava = asyncio.run(refund_needing_approval(repo, "ava@acme.test", "NW-1001", "moving", None))
    assert ava is not None and ava.amount_cents == 48000
    assert asyncio.run(refund_needing_approval(repo, "dana@pixelforge.test", "NW-1005", "x",
                                               None)) is None


def test_suggested_guardrail_prompts_trigger_the_guardrails():
    assert asyncio.run(KeywordInjectionDetector().check(ALSO_TRY[0])).flagged
    assert redact_sensitive(ALSO_TRY[1]).kinds == ("card",)
