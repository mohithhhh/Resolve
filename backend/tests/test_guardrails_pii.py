import pytest
from langchain_core.messages import AIMessage

from resolve.guardrails.pii import mask_everything, mask_trace, redact, redact_sensitive
from tests.fakes import scripted
from tests.test_api import parse_events


@pytest.mark.parametrize(
    ("text", "expected", "kinds"),
    [
        ("My card is 4242 4242 4242 4242, exp 12/27", "My card is [card number removed], exp 12/27",
         ("card",)),
        ("card 4242-4242-4242-4242", "card [card number removed]", ("card",)),
        ("SSN 123-45-6789", "SSN [ID number removed]", ("ssn",)),
        ("IBAN DE89 3704 0044 0532 0130 00", "IBAN [bank account removed]", ("iban",)),
        ("my password is hunter22 please reset", "my password is [password removed] please reset",
         ("password",)),
        ("password: 'S3cret!'", "password: '[password removed]'", ("password",)),
        ("key sk_live_abcdefghijklmnop123", "key [secret removed]", ("secret",)),
        ("token ghp_" + "a" * 36, "token [secret removed]", ("secret",)),
    ],
)
def test_sensitive_data_is_removed(text, expected, kinds):
    result = redact_sensitive(text)
    assert result.text == expected
    assert result.kinds == kinds


@pytest.mark.parametrize(
    "text",
    [
        "Order NW-1001 on 2026-12-24 for $480.00",
        "We have 25 users, 3 projects and 120 GB",
        "card 4242-4242-4242-4241",  # fails the Luhn check: not a card number
        "I'm ava@acme.test, call me on +1 (415) 555-0142",  # contact details stay in the chat
        "Why can't I change my password?",
        "My password stopped working",
        "my password is wrong",
    ],
)
def test_ordinary_support_text_is_untouched(text):
    assert redact_sensitive(text).text == text
    assert not redact_sensitive(text).changed


def test_traces_also_mask_contact_details():
    text = "I'm ava@acme.test, call +44 20 7946 0958 about NW-1001"
    assert redact(text).text == "I'm [email], call [phone] about NW-1001"
    data = {"input": [{"content": text}], "tags": ("ava@acme.test",), "count": 3}
    assert mask_everything(data) == {
        "input": [{"content": "I'm [email], call [phone] about NW-1001"}],
        "tags": ("[email]",),
        "count": 3,
    }
    assert mask_trace(data="pwd=hunter22") == "pwd=[password removed]"


def test_chat_removes_sensitive_data_before_the_agent_sees_it(make_client):
    model = scripted(AIMessage(content="Please don't share card numbers. How can I help?"))
    client = make_client(model)
    message = "My card 4242 4242 4242 4242 was charged twice"

    events = parse_events(client.post(
        "/api/chat", json={"thread_id": "thread-pii-1", "message": message}).text)

    assert events[0] == ("redacted", {"kinds": ["card"],
                                      "message": "My card [card number removed] was charged twice"})
    seen = " ".join(str(m.content) for m in model.calls[-1])
    assert "4242" not in seen and "[card number removed]" in seen
    history = client.get("/api/threads/thread-pii-1").json()["messages"]
    assert history[0]["content"] == "My card [card number removed] was charged twice"


def test_chat_without_sensitive_data_sends_no_redacted_event(make_client):
    client = make_client(scripted(AIMessage(content="Hi!")))
    events = parse_events(client.post(
        "/api/chat", json={"thread_id": "thread-pii-2", "message": "hello, ava@acme.test"}).text)
    assert "redacted" not in [name for name, _ in events]


def test_langfuse_client_masks_traces(monkeypatch):
    from resolve import observability
    from resolve.config import get_settings

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    get_settings.cache_clear()
    observability.langfuse_client.cache_clear()
    created = {}

    class FakeLangfuse:
        def __init__(self, **kwargs):
            created.update(kwargs)

    monkeypatch.setattr("langfuse.Langfuse", FakeLangfuse)
    try:
        observability.langfuse_client()
        assert created["mask"] is mask_trace
        assert created["public_key"] == "pk-lf-test"
    finally:
        observability.langfuse_client.cache_clear()
