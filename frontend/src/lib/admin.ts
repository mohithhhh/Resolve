import { errorMessage } from './api'

export type ApprovalStatus = 'pending_approval' | 'approved' | 'rejected'

export interface Approval {
  refund_id: string
  order_id: string
  order_description: string | null
  customer_name: string | null
  customer_email: string | null
  amount: string
  amount_cents: number
  reason: string
  status: ApprovalStatus
  requested_at: string
  decided_at: string | null
  decided_by: string | null
  note: string | null
  thread_id: string | null
}

export interface DecisionResult {
  approval: Approval
  resumed: boolean
  reply: string | null
}

const TOKEN_KEY = 'resolve.adminToken'
const REVIEWER_KEY = 'resolve.reviewer'

export const adminSettings = {
  token: () => localStorage.getItem(TOKEN_KEY) ?? '',
  reviewer: () => localStorage.getItem(REVIEWER_KEY) ?? '',
  save(token: string, reviewer: string) {
    localStorage.setItem(TOKEN_KEY, token)
    localStorage.setItem(REVIEWER_KEY, reviewer)
  },
}

function headers(): HeadersInit {
  const token = adminSettings.token()
  return {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  }
}

export async function listApprovals(status: ApprovalStatus | 'all'): Promise<Approval[]> {
  const response = await fetch(`/api/approvals?status=${status}`, { headers: headers() })
  if (!response.ok) throw new Error(await errorMessage(response, 'Could not load approvals'))
  return response.json()
}

export async function decide(
  refundId: string,
  action: 'approve' | 'reject',
  reviewer: string,
  note: string,
): Promise<DecisionResult> {
  const response = await fetch(`/api/approvals/${refundId}/${action}`, {
    method: 'POST',
    headers: headers(),
    body: JSON.stringify({ reviewer, note: note.trim() || null }),
  })
  if (!response.ok) throw new Error(await errorMessage(response, `Could not ${action}`))
  return response.json()
}
