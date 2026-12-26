import { readEvents } from './sse'
import { currentUserId } from './thread'
import type { ChatMessage, PendingApproval, Rating, StreamEvent, ThreadData } from './types'

/** The `detail` of a FastAPI error response, or a generic message. */
export async function errorMessage(response: Response, fallback: string): Promise<string> {
  try {
    const body: { detail?: unknown } = await response.json()
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // not JSON
  }
  return `${fallback} (${response.status})`
}

export async function* streamChat(
  threadId: string,
  message: string,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ thread_id: threadId, message, user_id: currentUserId() }),
    signal,
  })
  if (!response.ok || !response.body) {
    throw new Error(await errorMessage(response, 'Chat request failed'))
  }
  yield* readEvents(response.body)
}

export async function fetchThread(threadId: string): Promise<ThreadData> {
  const response = await fetch(`/api/threads/${threadId}`)
  if (!response.ok) throw new Error(`Could not load conversation (${response.status})`)
  const body: {
    messages: (Omit<ChatMessage, 'id'> & { id: string | null })[]
    pending_approval: PendingApproval | null
  } = await response.json()
  return {
    messages: body.messages.map((m) => ({ ...m, id: m.id ?? crypto.randomUUID() })),
    pendingApproval: body.pending_approval,
  }
}

/** Rate an answer. The rating is attached to the answer's trace in Langfuse. */
export async function sendFeedback(
  threadId: string,
  messageId: string,
  score: Rating,
): Promise<void> {
  const response = await fetch('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ thread_id: threadId, message_id: messageId, score }),
  })
  if (!response.ok) throw new Error(await errorMessage(response, 'Could not save your rating'))
}

/** Delete what Resolve remembers about this browser's customer. */
export async function forgetMe(): Promise<void> {
  const response = await fetch(`/api/users/${currentUserId()}/memory`, { method: 'DELETE' })
  if (!response.ok) throw new Error(await errorMessage(response, 'Could not forget you'))
}

export interface Persona {
  name: string
  email: string
  plan: string
  story: string
  tries: string[]
}

export interface DemoInfo {
  enabled: boolean
  personas: Persona[]
  also_try: string[]
}

/** Made-up customers to try in the public demo; `enabled` is false outside demo mode. */
export async function fetchDemo(): Promise<DemoInfo> {
  const response = await fetch('/api/demo')
  if (!response.ok) return { enabled: false, personas: [], also_try: [] }
  return response.json()
}
