# Roadmap

Work is split into weeks. Each item is a small, self-contained change.

## Week 1: Foundation

- [x] README and roadmap
- [x] Settings module and Python dependencies
- [x] FastAPI app with health endpoint
- [x] Chat model factory, Langfuse and LangSmith tracing
- [x] LangGraph agent graph with a first tool (order lookup)
- [x] Postgres checkpointer with in-memory fallback
- [x] Streaming chat endpoint (SSE) and thread history endpoint
- [x] Backend test suite with a fake chat model
- [x] React + TypeScript chat UI with streaming
- [x] Vercel config, LangGraph Studio config, CI workflow

## Week 2: RAG

- [x] Seed help-center articles for the fictional company (about 50 markdown files)
- [x] Ingest script: split, embed, store in pgvector
- [x] Keyword search (Postgres full-text) next to vector search
- [x] Hybrid retrieval with reciprocal rank fusion
- [x] Reranker step
- [x] Knowledge tool wired into the graph
- [x] Grade retrieved documents; rewrite the question and retry when they are not relevant
- [x] Citations in the answer and in the UI
- [x] "I don't know" path when the knowledge base has no answer
- [x] Tests for retrieval and the retry loop

## Week 3: Multiple agents and approvals

- [x] Seed data: customers, orders, subscriptions (SQL schema + seed script)
- [x] SQL tools for orders, subscriptions and refunds
- [x] MCP server exposing the account tools; load them with `langchain-mcp-adapters`
- [x] Supervisor graph routing to knowledge, account and action agents
- [x] Structured output for intent, sentiment and escalation
- [x] Refunds over $50 pause the graph with `interrupt()`
- [x] Approval API: list pending, approve, reject, resume
- [x] Admin approval queue in the UI
- [x] Long-term customer memory with the LangGraph store
- [x] Tests for routing and the approval flow

## Week 4: Evals and guardrails

- [x] Golden dataset (about 100 questions with expected answers and sources)
- [x] LLM-as-judge evaluators: faithfulness, relevance, routing accuracy
- [x] Tool-call correctness evaluator
- [x] Eval runner publishing to LangSmith experiments and Langfuse scores
- [ ] GitHub Action that runs evals on pull requests and fails on regressions
- [ ] PII redaction middleware
- [ ] Prompt-injection detection
- [ ] Groundedness check before sending answers
- [ ] Prompts moved to Langfuse prompt management
- [ ] Thumbs up/down in the UI recorded as Langfuse scores

## Week 5: Polish

- [ ] Admin dashboard: cost per conversation, latency, eval scores over time
- [ ] Rate limiting with Upstash Redis
- [ ] Public demo mode with seeded customers
- [ ] Architecture diagram
- [ ] README: live link, eval table, cost numbers, screenshots
- [ ] Final cleanup and hardening
