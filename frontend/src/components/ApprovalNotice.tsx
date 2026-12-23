import type { PendingApproval } from '../lib/types'

/** Shown to the customer while their refund waits for the billing team. */
export function ApprovalNotice({ approval }: { approval: PendingApproval }) {
  return (
    <div
      role="status"
      className="rounded-xl bg-white px-4 py-3 text-sm text-slate-700 ring-1 ring-amber-300"
    >
      <p className="font-medium text-slate-900">Refund waiting for approval</p>
      <p className="mt-1">
        Your refund of {approval.amount} for order {approval.order_id} is with our billing team.
        This page updates as soon as they decide.
      </p>
      <p className="mt-1 text-xs text-slate-400">Reference {approval.refund_id}</p>
    </div>
  )
}
