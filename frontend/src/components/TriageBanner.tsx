import type { Triage } from '../lib/types'

const AGENT_NAMES: Record<Triage['route'], string> = {
  knowledge: 'Help center',
  account: 'Account',
  action: 'Billing actions',
}

/** Shows which agent took the latest message, or that it was handed to a person. */
export function TriageBanner({ triage }: { triage: Triage }) {
  if (triage.escalate) {
    return (
      <div role="status" className="rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-800">
        Handed to the support team. A person will follow up by email.
      </div>
    )
  }
  return (
    <p className="text-xs text-slate-400">
      {AGENT_NAMES[triage.route]} agent · {triage.intent.replaceAll('_', ' ')} ·{' '}
      {triage.sentiment}
    </p>
  )
}
