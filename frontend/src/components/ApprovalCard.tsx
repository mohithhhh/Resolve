import { useState } from 'react'
import { decide, type Approval } from '../lib/admin'

const STATUS_STYLES: Record<Approval['status'], string> = {
  pending_approval: 'bg-amber-50 text-amber-800',
  approved: 'bg-emerald-50 text-emerald-800',
  rejected: 'bg-red-50 text-red-700',
}

const STATUS_LABELS: Record<Approval['status'], string> = {
  pending_approval: 'Waiting',
  approved: 'Approved',
  rejected: 'Rejected',
}

function formatTime(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

interface Props {
  approval: Approval
  reviewer: string
  onDecided: () => void
}

export function ApprovalCard({ approval: a, reviewer, onDecided }: Props) {
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [reply, setReply] = useState<string | null>(null)
  const pending = a.status === 'pending_approval'

  const act = async (action: 'approve' | 'reject') => {
    if (!reviewer.trim()) {
      setError('Enter your name above first.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const result = await decide(a.refund_id, action, reviewer.trim(), note)
      setReply(result.reply)
      onDecided()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <article className="rounded-xl bg-white p-4 text-sm ring-1 ring-slate-200">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="font-medium text-slate-900">
            {a.amount} · {a.order_id} {a.order_description && `· ${a.order_description}`}
          </p>
          <p className="text-slate-500">
            {a.customer_name ?? 'Unknown customer'}
            {a.customer_email && ` <${a.customer_email}>`}
          </p>
        </div>
        <span className={`rounded-full px-2 py-0.5 text-xs ${STATUS_STYLES[a.status]}`}>
          {STATUS_LABELS[a.status]}
        </span>
      </div>

      <p className="mt-2 text-slate-700">
        <span className="text-slate-500">Reason: </span>
        {a.reason}
      </p>
      <p className="mt-1 text-xs text-slate-400">
        {a.refund_id} · requested {formatTime(a.requested_at)}
        {a.decided_at && ` · decided ${formatTime(a.decided_at)} by ${a.decided_by}`}
      </p>
      {a.note && <p className="mt-1 text-slate-600">Note: {a.note}</p>}

      {pending && (
        <div className="mt-3 flex flex-col gap-2">
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            maxLength={500}
            rows={2}
            placeholder="Note for the customer (optional)"
            aria-label={`Note for ${a.refund_id}`}
            className="rounded-lg px-2 py-1.5 ring-1 ring-slate-200"
          />
          <div className="flex gap-2">
            <button
              disabled={busy}
              onClick={() => act('approve')}
              className="rounded-lg bg-emerald-600 px-3 py-1.5 text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              Approve
            </button>
            <button
              disabled={busy}
              onClick={() => act('reject')}
              className="rounded-lg px-3 py-1.5 text-red-700 ring-1 ring-red-200 hover:bg-red-50 disabled:opacity-50"
            >
              Reject
            </button>
          </div>
        </div>
      )}
      {reply && (
        <p className="mt-2 rounded-lg bg-slate-50 px-3 py-2 text-slate-600">
          Sent to the customer: {reply}
        </p>
      )}
      {error && (
        <p role="alert" className="mt-2 text-red-700">
          {error}
        </p>
      )}
    </article>
  )
}
