import { useEffect, useState } from 'react'
import { CountBars, DailyBars, DailyLines } from '../components/charts/Charts'
import { fetchMetrics, type Metrics } from '../lib/admin'

const RANGES = [7, 14, 30] as const
const ROUTE_LABELS: Record<string, string> = {
  knowledge: 'Help center',
  account: 'Account',
  action: 'Refunds and actions',
  handoff: 'Handed to a person',
  none: 'Blocked before routing',
}
const GUARDRAIL_LABELS: Record<string, string> = {
  pii_redacted: 'Sensitive data removed',
  prompt_injection: 'Prompt injection blocked',
  ungrounded: 'Unsupported answer retried',
}
const EVAL_METRICS = [
  'routing_accuracy',
  'tool_correctness',
  'approval_correctness',
  'source_hit',
  'faithfulness',
  'relevance',
]

const dollars = (v: number) => (v < 0.01 && v > 0 ? `$${v.toFixed(4)}` : `$${v.toFixed(2)}`)
const ms = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`)

function Tile({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="rounded-xl bg-white p-3 ring-1 ring-slate-200">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-slate-900 tabular-nums">{value}</p>
      {detail && <p className="text-xs text-slate-500">{detail}</p>}
    </div>
  )
}

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-xl bg-white p-4 ring-1 ring-slate-200">
      <h2 className="mb-3 text-sm font-medium text-slate-900">{title}</h2>
      {children}
    </section>
  )
}

export function DashboardPage() {
  const [days, setDays] = useState<number>(14)
  const [data, setData] = useState<Metrics | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchMetrics(days)
      .then((m) => {
        if (!cancelled) {
          setData(m)
          setError(null)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Could not load metrics.')
      })
    return () => {
      cancelled = true
    }
  }, [days])

  const t = data?.totals
  return (
    <div className="flex h-full flex-col bg-slate-50">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div>
          <h1 className="text-base font-semibold text-slate-900">Dashboard</h1>
          <p className="text-xs text-slate-500">Cost, latency, feedback and eval scores</p>
        </div>
        <nav className="flex items-center gap-1">
          <a
            href="#/admin"
            className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            Approvals
          </a>
          <a href="#/" className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100">
            Back to chat
          </a>
        </nav>
      </header>

      <main className="mx-auto flex w-full max-w-4xl flex-1 flex-col gap-3 overflow-y-auto p-4">
        <div className="flex gap-1" role="group" aria-label="Time range">
          {RANGES.map((r) => (
            <button
              key={r}
              onClick={() => setDays(r)}
              aria-pressed={days === r}
              className={`rounded-lg px-3 py-1 text-sm ${
                days === r ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              Last {r} days
            </button>
          ))}
        </div>

        {error && (
          <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
            {error} If the admin API needs a token, set it on the Approvals page.
          </p>
        )}

        {data && t && (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Tile
                label="Conversations"
                value={String(t.conversations)}
                detail={`${t.turns} messages`}
              />
              <Tile
                label="Cost per conversation"
                value={
                  t.cost_per_conversation_usd === null ? '–' : dollars(t.cost_per_conversation_usd)
                }
                detail={`${dollars(t.cost_usd)} in total (estimate)`}
              />
              <Tile
                label="Response time (median)"
                value={t.latency_ms_p50 === null ? '–' : ms(t.latency_ms_p50)}
                detail={
                  t.latency_ms_p95 === null ? undefined : `95th percentile ${ms(t.latency_ms_p95)}`
                }
              />
              <Tile
                label="Helpful ratings"
                value={
                  data.feedback.satisfaction === null
                    ? '–'
                    : `${Math.round(data.feedback.satisfaction * 100)}%`
                }
                detail={`${data.feedback.up} up · ${data.feedback.down} down`}
              />
            </div>

            {data.daily.length === 0 ? (
              <Card title="Activity">
                <p className="text-sm text-slate-500">No conversations in this period yet.</p>
              </Card>
            ) : (
              <div className="grid gap-3 md:grid-cols-2">
                <Card title="Conversations per day">
                  <DailyBars
                    label="Conversations"
                    points={data.daily.map((d) => ({ date: d.date, value: d.conversations }))}
                    format={(v) => (Number.isInteger(v) ? String(v) : v.toFixed(1))}
                  />
                </Card>
                <Card title="Estimated cost per day">
                  <DailyBars
                    label="Cost"
                    points={data.daily.map((d) => ({ date: d.date, value: d.cost_usd }))}
                    format={dollars}
                  />
                </Card>
                <Card title="Response time">
                  <DailyLines
                    dates={data.daily.map((d) => d.date)}
                    series={[
                      { name: 'Median', values: data.daily.map((d) => d.latency_ms_p50) },
                      { name: '95th percentile', values: data.daily.map((d) => d.latency_ms_p95) },
                    ]}
                    format={ms}
                  />
                </Card>
                <Card title="Who handled it">
                  <CountBars counts={data.routes} labels={ROUTE_LABELS} />
                  <h3 className="mt-4 mb-2 text-xs font-medium text-slate-500">Guardrails</h3>
                  <CountBars counts={data.guardrails} labels={GUARDRAIL_LABELS} />
                </Card>
              </div>
            )}

            {data.daily.length > 0 && (
              <details className="rounded-xl bg-white p-4 text-sm ring-1 ring-slate-200">
                <summary className="cursor-pointer text-slate-700">
                  Daily numbers as a table
                </summary>
                <table className="mt-2 w-full text-left tabular-nums">
                  <thead className="text-xs text-slate-500">
                    <tr>
                      <th className="py-1">Date</th>
                      <th>Conversations</th>
                      <th>Messages</th>
                      <th>Cost</th>
                      <th>Median</th>
                      <th>95th pct.</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.daily.map((d) => (
                      <tr key={d.date} className="border-t border-slate-100">
                        <td className="py-1">{d.date}</td>
                        <td>{d.conversations}</td>
                        <td>{d.turns}</td>
                        <td>{dollars(d.cost_usd)}</td>
                        <td>{d.latency_ms_p50 === null ? '–' : ms(d.latency_ms_p50)}</td>
                        <td>{d.latency_ms_p95 === null ? '–' : ms(d.latency_ms_p95)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </details>
            )}

            <Card title="Eval scores over time">
              {data.evals.length === 0 ? (
                <p className="text-sm text-slate-500">
                  No eval runs recorded. Run the evals with <code>--record</code>.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm tabular-nums">
                    <thead className="text-xs text-slate-500">
                      <tr>
                        <th className="py-1 pr-3">Date</th>
                        <th className="pr-3">Mode</th>
                        {EVAL_METRICS.map((m) => (
                          <th key={m} className="pr-3">
                            {m.replace('_', ' ')}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {[...data.evals].reverse().map((run, i) => (
                        <tr
                          key={`${run.date}-${run.mode}-${i}`}
                          className="border-t border-slate-100"
                        >
                          <td className="py-1 pr-3">{run.date}</td>
                          <td className="pr-3 text-slate-500">{run.mode}</td>
                          {EVAL_METRICS.map((m) => (
                            <td key={m} className="pr-3">
                              {run.metrics[m] == null ? '–' : (run.metrics[m] as number).toFixed(2)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>

            <Card title="Latest messages">
              {data.recent.length === 0 ? (
                <p className="text-sm text-slate-500">None yet.</p>
              ) : (
                <table className="w-full text-left text-sm tabular-nums">
                  <thead className="text-xs text-slate-500">
                    <tr>
                      <th className="py-1">When</th>
                      <th>Handled by</th>
                      <th>Time</th>
                      <th>Tokens</th>
                      <th>Cost</th>
                      <th>Guardrails</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent.map((r) => (
                      <tr key={`${r.thread_id}-${r.at}`} className="border-t border-slate-100">
                        <td className="py-1">{new Date(r.at).toLocaleString()}</td>
                        <td>{ROUTE_LABELS[r.route ?? 'none'] ?? r.route}</td>
                        <td>{ms(r.latency_ms)}</td>
                        <td>{r.input_tokens + r.output_tokens}</td>
                        <td>{dollars(r.cost_usd)}</td>
                        <td className="text-slate-500">
                          {r.error
                            ? 'Error'
                            : r.guardrails.map((g) => GUARDRAIL_LABELS[g] ?? g).join(', ') || '–'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </Card>
          </>
        )}
      </main>
    </div>
  )
}
