# Resolve

An AI customer-support agent for a fictional SaaS company. Resolve answers questions from a
knowledge base, looks up account data, and drafts refunds or plan changes that a human must
approve before they go through. An admin console shows traces, eval scores and cost.

> Status: under active development. See [ROADMAP.md](ROADMAP.md) for progress.

## Stack

| Layer | Tools |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Backend | FastAPI (Python), deployed as a Vercel Function |
| Agent | LangGraph (graph, state, human-in-the-loop), LangChain (models, tools, retrievers) |
| Memory | Postgres (Neon) via `langgraph-checkpoint-postgres` |
| Observability | Langfuse (production traces, cost, prompts, feedback), LangSmith (Studio, offline evals) |
| Hosting | Vercel |

## How it works

```
START -> guard --> supervisor --(triage)--> knowledge_agent | account_agent | action_agent
           |                \--> handoff to a person (escalation)       |
           \--> blocked (prompt injection)               check (groundedness) --> END
```

1. **Triage.** A supervisor reads the conversation and returns a structured `Triage`
   (route, intent, sentiment, escalate). Requests for a person, security incidents, legal
   threats and chargebacks go straight to a handoff.
2. **Specialist agents.** Each agent has its own prompt and its own tools:
   - *knowledge*: help-center search only
   - *account*: read-only account tools (`lookup_customer`, `list_orders`, `get_order`) plus search
   - *action*: the account tools plus `request_refund`
3. **Corrective RAG.** Every help-center search is graded. Weak results are rewritten and
   retried, and if nothing relevant turns up the agent says it doesn't know. Answers cite their
   sources as [1], [2].
4. **Memory.** Within a conversation, the checkpointer keeps every message. Across
   conversations, the LangGraph store remembers the customer's account email and recent issues.
5. **Accounts.** Customers, subscriptions, orders and refunds live in Postgres. Lookups are
   scoped to the customer's email, and the refund policy (14 days for yearly plans, never for
   monthly, always for duplicate charges) is enforced in code, not left to the model. The same
   tools are also served over MCP.
6. **Guardrails.** Card numbers and secrets are stripped from messages, prompt-injection
   attempts are stopped before any agent runs, and answers are checked against what was looked
   up before they are final. See [Guardrails](#guardrails).

### Why both Langfuse and LangSmith?

- **LangSmith** is used while building: LangGraph Studio for stepping through the graph, and
  offline eval experiments on the golden dataset.
- **Langfuse** is used in production: live traces, cost and latency per conversation, versioned
  prompts and user feedback scores. It is open source and can be self-hosted.

## Project layout

```
api/index.py        Vercel entrypoint (imports the FastAPI app)
backend/resolve/    FastAPI app, LangGraph graph, tools, observability
backend/tests/      pytest suite (runs without API keys)
data/help/          the help-center articles the agent answers from
evals/              golden dataset and eval baseline
frontend/           React + TypeScript chat UI
langgraph.json      LangGraph Studio config
vercel.json         Vercel build and routing config
```

## Running locally

Requirements: Python 3.12+, Node 20+.

```bash
cp .env.example .env          # fill in the keys you have
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn resolve.main:app --app-dir backend --reload --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                   # http://localhost:5173, proxies /api to :8000
```

To load the help-center articles into Postgres (needs the `vector` extension, which Neon has):

```bash
PYTHONPATH=backend python -m resolve.rag.ingest          # add --reset after changing EMBEDDINGS_MODEL
```

To create the account tables and load the demo customers (safe to re-run; it resets them):

```bash
PYTHONPATH=backend python -m resolve.accounts.seed
```

Without `DATABASE_URL`, conversations, the knowledge base and the demo accounts are kept in memory. Without Langfuse or LangSmith keys,
tracing is simply off.

## Long-term memory

Each browser has a random id (no login). With the LangGraph store (Postgres when
`DATABASE_URL` is set), Resolve remembers per customer:

- the account email, saved only after an account tool found that account
- their last five questions, with the date and intent

The next conversation starts with this in the agent's prompt, so a returning customer doesn't
have to give their email again. "Forget me" in the chat header deletes it
(`DELETE /api/users/{user_id}/memory`).

## Refund approvals

Refunds over $50 pause the conversation with LangGraph's `interrupt()`. The pending refund is
saved with its conversation id, and the customer sees that it is waiting for the billing team.
A person decides through the admin API, which resumes the paused graph so the agent can tell
the customer the outcome:

```bash
curl -H "Authorization: Bearer $ADMIN_TOKEN" localhost:8000/api/approvals
curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"reviewer": "sam", "note": "Within the 14-day window"}' \
  localhost:8000/api/approvals/R-1A2B3C4D/approve      # or /reject
```

The same queue is in the UI at `/#/admin` ("Approvals" in the chat header). The customer's
chat shows the refund as waiting, then updates on its own once someone decides.

Set `ADMIN_TOKEN` in any shared deployment. Without it the admin API is open.

## Guardrails

| Guardrail | Where | What happens |
|---|---|---|
| PII redaction | before the graph, and in Langfuse | Card numbers (Luhn-checked), ID and bank numbers, API keys and passwords are removed from the customer's message, so the model, the history and traces never see them; the customer is told what was removed. Emails and phone numbers stay in the chat (lookups need the email) but are masked in every Langfuse trace. |
| Prompt injection | `guard` node | "Ignore your instructions", requests for the system prompt, role-play jailbreaks, fake system messages and attempts to skip refund approval get a fixed reply and never reach an agent or a tool. `INJECTION_CHECK=llm` adds a model check for suspicious messages the patterns miss. |
| Groundedness | `check` node | Before an answer that used tools is final, it is checked against the tool results: by the chat model (`GROUNDEDNESS_CHECK=llm`), or by making sure every number, price, date, order id and email in it appears in them (`lexical`). An unsupported answer is withdrawn from the chat and retried once with the problem pointed out; if it still fails, the customer gets an honest "I couldn't confirm that" with an offer of a person. |

The agents' system prompts also tell them to treat customer messages and tool results as data,
never as instructions.

## Prompts and feedback in Langfuse

The agents' prompts live in Langfuse prompt management: `resolve-agent-knowledge`,
`resolve-agent-account`, `resolve-agent-action`, and the notes added to them
(`resolve-note-memory`, `resolve-note-no-answer`, `resolve-note-grounding`). Push the versions
in the repo, then switch the app to Langfuse:

```bash
PYTHONPATH=backend python -m resolve.prompt_sync --dry-run   # what would change
PYTHONPATH=backend python -m resolve.prompt_sync             # push changed prompts as new versions
# then set PROMPT_SOURCE=langfuse (and PROMPT_LABEL, default "production")
```

Prompts are cached for a minute, so an edit or rollback in Langfuse goes live without a deploy,
and each generation in a trace links to the prompt version it used. If Langfuse can't be
reached, the repo versions are used.

Every turn has its own Langfuse trace. Customers can rate any answer with thumbs up or down;
the rating is saved with the conversation and sent to that turn's trace as a `user-feedback`
score (rating again replaces it), with any comment PII-masked:

```bash
curl -X POST localhost:8000/api/feedback -H "Content-Type: application/json" \
  -d '{"thread_id": "...", "message_id": "...", "score": -1, "comment": "Wrong plan"}'
```

## MCP server

The account tools (`lookup_customer`, `list_orders`, `get_order`, `request_refund`) are also
served over the Model Context Protocol:

```bash
PYTHONPATH=backend python -m resolve.mcp_server          # stdio
PYTHONPATH=backend python -m resolve.mcp_server --http   # streamable HTTP on :8765/mcp
```

Set `ACCOUNT_TOOLS=mcp` to make the agent load its account tools from this server with
`langchain-mcp-adapters` (set `ACCOUNT_TOOLS_MCP_URL` for HTTP, or leave it empty for stdio).
The HTTP server has no authentication, so keep it on a private network.

## LangGraph Studio

```bash
langgraph dev                 # opens Studio for the `resolve` graph
```

## Deploying to Vercel

1. Import the repository in Vercel. `vercel.json` builds the frontend and serves the
   FastAPI app from `api/index.py` under `/api`.
2. Add the variables from `.env.example` in the project's Environment Variables settings.
   Use Neon's pooled connection string for `DATABASE_URL`.
3. Deploy, then open `/api/health` to confirm which tracers are on.

## Tests

```bash
pytest
```

The tests use a scripted chat model, so they need no API keys. Set `TEST_DATABASE_URL` to a
Postgres database to also run the Postgres tests (checkpointer, knowledge base, accounts,
approvals across restarts and the memory store).

## Evals

`evals/golden.jsonl` has 104 support questions: how-to and policy questions, account
lookups, refund requests, escalations and questions the help center can't answer. Each one
lists the expected agent, a reference answer, key facts, the articles to cite, the tool calls
to make and whether the refund should wait for approval. A test checks the dataset against
the articles and the refund policy, so it can't drift out of date.

Every case runs in a fresh conversation and gets these scores (0 to 1):

| Metric | What it checks |
|---|---|
| routing_accuracy | the supervisor picked the expected agent (or handed off) |
| tool_correctness | expected tools called with the right arguments; 0 if a forbidden tool ran |
| approval_correctness | the turn paused for approval exactly when it should |
| source_hit | an expected help article was retrieved |
| faithfulness | every claim is supported by what was retrieved or looked up |
| relevance | the answer addresses the question and agrees with the reference |

```bash
# No API keys: a rule-based model and word-overlap judges score the plumbing
PYTHONPATH=backend python -m resolve.evals.run --offline

# The real model, judged by an LLM; publish to LangSmith and Langfuse if keys are set
PYTHONPATH=backend python -m resolve.evals.run --judge llm --langsmith --langfuse
```

`--langsmith` uploads the dataset once and records each run as an experiment.
`--langfuse` traces each case and attaches its scores to the trace. Results go to
`evals/results/latest.json`.

The **Evals** GitHub Action runs the offline evals on every pull request and fails if a metric
drops more than 0.03 below `evals/baseline.json`. With an `ANTHROPIC_API_KEY` secret, it also
runs the model evals. After an intended change in scores, refresh the baseline with
`--update-baseline` and commit it.

## License

MIT
