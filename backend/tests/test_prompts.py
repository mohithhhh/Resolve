from types import SimpleNamespace

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage

from resolve.config import get_settings
from resolve.graph.prompts import (
    LOCAL_PROMPTS,
    agent_prompt,
    compile_template,
    load_prompt,
)
from resolve.prompt_sync import sync
from tests.fakes import scripted
from tests.test_api import parse_events


class FakeLangfuse:
    """Serves prompts like Langfuse: by name and label, with versions."""

    def __init__(self, prompts=None, fail=False):
        self.prompts = dict(prompts or {})
        self.fail = fail
        self.created = []
        self.requests = []

    def get_prompt(self, name, label=None, type="text", cache_ttl_seconds=None, fallback=None):
        self.requests.append((name, label))
        if self.fail:
            raise RuntimeError("Langfuse is down")
        if name not in self.prompts:
            if fallback is not None:
                return SimpleNamespace(prompt=fallback, version=None, is_fallback=True)
            raise LookupError(name)
        return SimpleNamespace(prompt=self.prompts[name], version=7, is_fallback=False)

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        self.prompts[kwargs["name"]] = kwargs["prompt"]


@pytest.fixture
def langfuse(monkeypatch):
    client = FakeLangfuse()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("PROMPT_SOURCE", "langfuse")
    monkeypatch.setenv("PROMPT_LABEL", "staging")
    get_settings.cache_clear()
    monkeypatch.setattr("resolve.observability.langfuse_client", lambda: client)
    monkeypatch.setattr("resolve.observability.langfuse_callbacks", list)
    return client


def test_repo_prompts_are_used_by_default():
    prompt = load_prompt("resolve-agent-account")
    assert prompt.client is None and prompt.version is None
    assert prompt.template == LOCAL_PROMPTS["resolve-agent-account"]
    assert "account tools" in prompt.template


def test_every_agent_has_a_prompt_and_variables_compile():
    for route in ("knowledge", "account", "action"):
        assert f"resolve-agent-{route}" in LOCAL_PROMPTS
    text = agent_prompt("knowledge", "not_found", memory="Email: ava@acme.test",
                        unsupported=["30 days"]).template
    assert "Email: ava@acme.test" in text and "30 days" in text
    assert "no article that answers" in text and "{{" not in text
    assert compile_template("Hi {{ name }}, {{other}}", name="Ava") == "Hi Ava, {{other}}"


def test_prompts_come_from_langfuse_with_the_label(langfuse):
    langfuse.prompts["resolve-agent-knowledge"] = "You are a pirate support agent."
    langfuse.prompts["resolve-note-memory"] = "\nKnown: {{memory}}"
    prompt = agent_prompt("knowledge", memory="Plan: Pro")
    assert prompt.template == "You are a pirate support agent.\nKnown: Plan: Pro"
    assert prompt.version == 7
    assert ("resolve-agent-knowledge", "staging") in langfuse.requests


def test_missing_prompts_and_outages_fall_back_to_the_repo(langfuse):
    assert load_prompt("resolve-agent-action").template == LOCAL_PROMPTS["resolve-agent-action"]
    assert load_prompt("resolve-agent-action").client is None
    langfuse.fail = True
    assert load_prompt("resolve-agent-action").template == LOCAL_PROMPTS["resolve-agent-action"]


def test_generation_is_linked_to_the_langfuse_prompt(langfuse, make_client, monkeypatch):
    from resolve.routes import chat

    langfuse.prompts["resolve-agent-knowledge"] = "Managed prompt v7."
    seen = []

    class Capture(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, *, metadata=None, **kwargs):
            seen.append(((metadata or {}).get("langfuse_prompt"), messages[0][0].content))

    real_config = chat.run_config
    monkeypatch.setattr(chat, "run_config", lambda *a: {**real_config(*a), "callbacks": [Capture()]})
    client = make_client(scripted(AIMessage(content="Hello!")))
    events = parse_events(client.post(
        "/api/chat", json={"thread_id": "thread-prompt-1", "message": "hello"}).text)

    assert events[-1][0] == "done"
    linked, system_text = seen[0]
    assert linked is not None and linked.version == 7
    assert system_text == "Managed prompt v7."


def test_sync_pushes_only_changed_prompts():
    client = FakeLangfuse({name: text for name, text in LOCAL_PROMPTS.items()})
    client.prompts["resolve-agent-action"] = "an older version"
    del client.prompts["resolve-note-grounding"]

    assert sync(client, "production", dry_run=True) == ["resolve-agent-action",
                                                         "resolve-note-grounding"]
    assert client.created == []
    assert sync(client, "production") == ["resolve-agent-action", "resolve-note-grounding"]
    assert {c["name"] for c in client.created} == {"resolve-agent-action", "resolve-note-grounding"}
    assert all(c["labels"] == ["production"] and c["type"] == "text" for c in client.created)
    assert sync(client, "production") == []


def test_sync_needs_langfuse_keys(capsys):
    from resolve.prompt_sync import main

    assert main([]) == 1
    assert "LANGFUSE_PUBLIC_KEY" in capsys.readouterr().err
