import { readEvents } from './sse'
import type { ChatMessage, StreamEvent } from './types'

export async function* streamChat(
  threadId: string,
  message: string,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ thread_id: threadId, message }),
    signal,
  })
  if (!response.ok || !response.body) {
    throw new Error(`Chat request failed (${response.status})`)
  }
  yield* readEvents(response.body)
}

export async function fetchThread(threadId: string): Promise<ChatMessage[]> {
  const response = await fetch(`/api/threads/${threadId}`)
  if (!response.ok) throw new Error(`Could not load conversation (${response.status})`)
  const body: { messages: Omit<ChatMessage, 'id'>[] } = await response.json()
  return body.messages.map((m) => ({ ...m, id: crypto.randomUUID() }))
}
