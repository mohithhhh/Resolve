import { useCallback, useEffect, useState } from 'react'
import { ApprovalCard } from '../components/ApprovalCard'
import { adminSettings, listApprovals, type Approval } from '../lib/admin'

const REFRESH_MS = 10000

type Tab = 'pending' | 'decided'

export function AdminPage() {
  const [tab, setTab] = useState<Tab>('pending')
  const [approvals, setApprovals] = useState<Approval[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [token, setToken] = useState(adminSettings.token)
  const [reviewer, setReviewer] = useState(adminSettings.reviewer)

  const [refreshKey, setRefreshKey] = useState(0)
  const reload = useCallback(() => setRefreshKey((k) => k + 1), [])

  useEffect(() => {
    let cancelled = false
    const fetchApprovals = () =>
      listApprovals(tab === 'pending' ? 'pending_approval' : 'all')
        .then((items) => {
          if (cancelled) return
          setApprovals(
            tab === 'pending' ? items : items.filter((a) => a.status !== 'pending_approval'),
          )
          setError(null)
        })
        .catch((err: unknown) => {
          if (!cancelled) setError(err instanceof Error ? err.message : 'Could not load approvals.')
        })
        .finally(() => {
          if (!cancelled) setLoading(false)
        })
    void fetchApprovals()
    const timer = setInterval(() => void fetchApprovals(), REFRESH_MS)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [tab, refreshKey])

  const saveSettings = () => {
    adminSettings.save(token.trim(), reviewer.trim())
    reload()
  }

  return (
    <div className="flex h-full flex-col bg-slate-50">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div>
          <h1 className="text-base font-semibold text-slate-900">Refund approvals</h1>
          <p className="text-xs text-slate-500">Refunds over $50 wait here for a person</p>
        </div>
        <nav className="flex items-center gap-1">
          <a
            href="#/dashboard"
            className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            Dashboard
          </a>
          <a href="#/" className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100">
            Back to chat
          </a>
        </nav>
      </header>

      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-3 overflow-y-auto p-4">
        <form
          className="flex flex-wrap items-end gap-2 rounded-xl bg-white p-3 ring-1 ring-slate-200"
          onSubmit={(e) => {
            e.preventDefault()
            saveSettings()
          }}
        >
          <label className="flex flex-1 flex-col text-xs text-slate-500">
            Your name
            <input
              value={reviewer}
              onChange={(e) => setReviewer(e.target.value)}
              placeholder="e.g. Sam (billing)"
              className="mt-1 rounded-lg px-2 py-1.5 text-sm text-slate-900 ring-1 ring-slate-200"
            />
          </label>
          <label className="flex flex-1 flex-col text-xs text-slate-500">
            Admin token
            <input
              type="password"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Only needed if ADMIN_TOKEN is set"
              className="mt-1 rounded-lg px-2 py-1.5 text-sm text-slate-900 ring-1 ring-slate-200"
            />
          </label>
          <button className="rounded-lg bg-slate-800 px-3 py-1.5 text-sm text-white hover:bg-slate-700">
            Save
          </button>
        </form>

        <div className="flex gap-1" role="tablist">
          {(['pending', 'decided'] as const).map((t) => (
            <button
              key={t}
              role="tab"
              aria-selected={tab === t}
              onClick={() => {
                setLoading(true)
                setTab(t)
              }}
              className={`rounded-lg px-3 py-1.5 text-sm ${
                tab === t ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              {t === 'pending' ? 'Waiting' : 'Decided'}
            </button>
          ))}
        </div>

        {error && (
          <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
            {error}
          </p>
        )}
        {!loading && !error && approvals.length === 0 && (
          <p className="py-8 text-center text-sm text-slate-500">
            {tab === 'pending' ? 'Nothing is waiting for approval.' : 'No decisions yet.'}
          </p>
        )}
        {approvals.map((a) => (
          <ApprovalCard key={a.refund_id} approval={a} reviewer={reviewer} onDecided={reload} />
        ))}
      </main>
    </div>
  )
}
