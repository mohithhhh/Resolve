import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchThread, streamChat } from './api'
import { currentThreadId, startNewThread } from './thread'
import type { ChatMessage, Triage } from './types'

const TOOL_LABELS: Record<string, string> = {
  lookup_customer: 'Looking up your account',
  list_orders: 'Checking your orders',
  get_order: 'Looking up your order',
  request_refund: 'Requesting a refund',
  search_help_center: 'Searching the help center',
}

export function toolLabel(name: string): string {
  return TOOL_LABELS[name] ?? `Using ${name}`
}

export function useChat() {
  const [threadId, setThreadId] = useState(currentThreadId)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [streaming, setStreaming] = useState(false)
  const [activity, setActivity] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [triage, setTriage] = useState<Triage | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchThread(threadId)
      .then((history) => {
        if (!cancelled) setMessages(history)
      })
      .catch(() => {
        if (!cancelled) setError('Could not load this conversation.')
      })
    return () => {
      cancelled = true
    }
  }, [threadId])

  const send = useCallback(
    async (text: string) => {
      const message = text.trim()
      if (!message || streaming) return

      const assistantId = crypto.randomUUID()
      setError(null)
      setStreaming(true)
      setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: 'user', content: message }])

      const appendToAssistant = (piece: string) =>
        setMessages((prev) => {
          const last = prev.at(-1)
          if (last?.id === assistantId) {
            return [...prev.slice(0, -1), { ...last, content: last.content + piece }]
          }
          return [...prev, { id: assistantId, role: 'assistant', content: piece }]
        })

      const controller = new AbortController()
      abortRef.current = controller
      try {
        for await (const { event, data } of streamChat(threadId, message, controller.signal)) {
          if (event === 'token') {
            setActivity(null)
            appendToAssistant(data.text)
          } else if (event === 'triage') {
            setTriage(data)
          } else if (event === 'tool_call') {
            setActivity(toolLabel(data.name))
          } else if (event === 'tool_result') {
            setMessages((prev) => [
              ...prev,
              { id: crypto.randomUUID(), role: 'tool', name: data.name, content: data.content },
            ])
          } else if (event === 'sources') {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, sources: data.sources } : m)),
            )
          } else if (event === 'error') {
            setError(data.message)
          }
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Something went wrong.')
        }
      } finally {
        setStreaming(false)
        setActivity(null)
        abortRef.current = null
      }
    },
    [streaming, threadId],
  )

  const newConversation = useCallback(() => {
    abortRef.current?.abort()
    setMessages([])
    setError(null)
    setTriage(null)
    setThreadId(startNewThread())
  }, [])

  return { threadId, messages, streaming, activity, error, triage, send, newConversation }
}
