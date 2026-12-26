import json

from langchain_core.messages import AIMessage, HumanMessage

from fakes import scripted


def parse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def tool_call(name: str, **args: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call-1"}])


def test_health(make_client):
    client = make_client(scripted())
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["tracing"] == {"langfuse": False, "langsmith": False}


def test_chat_streams_tool_call_result_and_answer(make_client):
    client = make_client(
        scripted(
            tool_call("get_order", email="ava@acme.test", order_id="NW-1001"),
            AIMessage(content="It is paid."),
        )
    )

    response = client.post("/api/chat", json={"thread_id": "thread-001", "message": "NW-1001?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_events(response.text)
    assert [name for name, _ in events] == [
        "triage", "route", "tool_call", "tool_result", "token", "done",
    ]
    assert events[0][1]["intent"] == "order_status"
    assert events[1][1] == {"agent": "account"}
    assert events[2][1] == {"name": "get_order"}
    assert "NW-1001: Team (yearly), $480.00, paid" in events[3][1]["content"]
    assert events[4][1] == {"text": "It is paid."}


def test_conversation_is_remembered_across_turns(make_client):
    model = scripted(AIMessage(content="Hi Sam!"), AIMessage(content="Your name is Sam."))
    client = make_client(model)

    client.post("/api/chat", json={"thread_id": "thread-002", "message": "I'm Sam"})
    client.post("/api/chat", json={"thread_id": "thread-002", "message": "Who am I?"})

    second_call = model.calls[1]
    human_texts = [m.content for m in second_call if isinstance(m, HumanMessage)]
    assert human_texts == ["I'm Sam", "Who am I?"]

    history = client.get("/api/threads/thread-002").json()["messages"]
    assert [(m["role"], m["content"]) for m in history] == [
        ("user", "I'm Sam"),
        ("assistant", "Hi Sam!"),
        ("user", "Who am I?"),
        ("assistant", "Your name is Sam."),
    ]


def test_threads_are_isolated(make_client):
    client = make_client(scripted(AIMessage(content="One"), AIMessage(content="Two")))
    client.post("/api/chat", json={"thread_id": "thread-aaa", "message": "first"})
    client.post("/api/chat", json={"thread_id": "thread-bbb", "message": "second"})

    history = client.get("/api/threads/thread-bbb").json()["messages"]
    assert [m["content"] for m in history] == ["second", "Two"]


def test_unknown_thread_has_no_messages(make_client):
    client = make_client(scripted())
    assert client.get("/api/threads/never-used").json() == {
        "thread_id": "never-used",
        "messages": [],
        "pending_approval": None,
    }


def test_model_failure_streams_error_event(make_client):
    client = make_client(scripted())  # no replies left: the model raises

    response = client.post("/api/chat", json={"thread_id": "thread-003", "message": "hello"})

    events = parse_events(response.text)
    assert events[-1][0] == "error"
    assert "try again" in events[-1][1]["message"]


def test_request_validation(make_client):
    client = make_client(scripted())
    assert client.post("/api/chat", json={"thread_id": "bad id!", "message": "x"}).status_code == 422
    assert client.post("/api/chat", json={"thread_id": "thread-004", "message": ""}).status_code == 422
    assert client.get("/api/threads/bad!").status_code == 422


def test_chat_streams_retried_searches(make_client):
    client = make_client(scripted(
        tool_call("search_help_center", query="money back annual"),
        AIMessage(content="Yearly plans can be refunded within 14 days."),
    ))

    response = client.post("/api/chat", json={
        "thread_id": "thread-005", "message": "Can I get my money back on an annual plan?",
    })

    names = [name for name, _ in parse_events(response.text)]
    assert names == [
        "triage", "route", "tool_call", "tool_result", "tool_call", "tool_result", "token", "done",
    ]


def test_answer_citations_are_streamed_and_kept_in_history(make_client):
    client = make_client(scripted(
        tool_call("search_help_center", query="refund how long"),
        AIMessage(content="Refunds appear within 5 to 10 business days [1]."),
    ))

    response = client.post("/api/chat", json={"thread_id": "thread-006", "message": "Refund time?"})

    events = parse_events(response.text)
    sources_event = next(data for name, data in events if name == "sources")
    cited = sources_event["sources"]
    assert [s["number"] for s in cited] == [1]
    assert cited[0]["source"] == "billing/refund-policy"
    assert [name for name, _ in events][-2:] == ["sources", "done"]

    history = client.get("/api/threads/thread-006").json()["messages"]
    answer = history[-1]
    assert answer["role"] == "assistant"
    assert answer["sources"] == cited
    assert history[0]["sources"] == []


def test_answers_without_citations_have_no_sources(make_client):
    client = make_client(scripted(
        tool_call("search_help_center", query="refund how long"),
        AIMessage(content="Refunds take about a week."),
    ))
    response = client.post("/api/chat", json={"thread_id": "thread-007", "message": "Refund time?"})
    assert "sources" not in [name for name, _ in parse_events(response.text)]


def test_chat_streams_the_handoff_when_escalated(make_client):
    client = make_client(scripted())
    response = client.post(
        "/api/chat", json={"thread_id": "thread-handoff", "message": "Let me speak to a human"}
    )
    events = parse_events(response.text)
    assert [name for name, _ in events] == ["triage", "token", "done"]
    assert events[0][1]["escalate"] is True
    assert "passed this conversation to our support team" in events[1][1]["text"]


def test_architecture_diagram_matches_the_graph():
    from resolve.graph import diagram

    assert diagram.main(["--check"]) == 0, "run: PYTHONPATH=backend python -m resolve.graph.diagram"
