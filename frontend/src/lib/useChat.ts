import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchThread, forgetMe, sendFeedback, streamChat } from './api'
import { currentThreadId, startNewThread } from './thread'
import type { ChatMessage, PendingApproval, Rating, Triage } from './types'

const APPROVAL_POLL_MS = 4000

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

const REDACTED_LABELS: Record<string, string> = {
  card: 'a card number',
  ssn: 'an ID number',
  iban: 'a bank account number',
  secret: 'an API key',
  password: 'a password',
}

/** Tells the customer what was taken out of their message before it was sent. */
export function redactionNotice(kinds: string[]): string {
  const labels = kinds.map((kind) => REDACTED_LABELS[kind] ?? 'sensitive details')
  const list =
    labels.length > 1 ? `${labels.slice(0, -1).join(', ')} and ${labels.at(-1)}` : labels[0]
  return `For your safety, we removed ${list} from your message. Our support team never needs it.`
}

export function useChat() {
  const [threadId, setThreadId] = useState(currentThreadId)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [streaming, setStreaming] = useState(false)
  const [activity, setActivity] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [triage, setTriage] = useState<Triage | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [pendingApproval, setPendingApproval] = useState<PendingApproval | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchThread(threadId)
      .then((thread) => {
        if (cancelled) return
        setMessages(thread.messages)
        setPendingApproval(thread.pendingApproval)
      })
      .catch(() => {
        if (!cancelled) setError('Could not load this conversation.')
      })
    return () => {
      cancelled = true
    }
  }, [threadId])

  // While a refund waits for the billing team, check back until the conversation resumes.
  useEffect(() => {
    if (!pendingApproval) return
    const timer = setInterval(() => {
      fetchThread(threadId)
        .then((thread) => {
          if (thread.pendingApproval) return
          setMessages(thread.messages)
          setPendingApproval(null)
        })
        .catch(() => {})
    }, APPROVAL_POLL_MS)
    return () => clearInterval(timer)
  }, [pendingApproval, threadId])

  const send = useCallback(
    async (text: string) => {
      const message = text.trim()
      if (!message || streaming || pendingApproval) return

      const assistantId = crypto.randomUUID()
      const userId = crypto.randomUUID()
      setError(null)
      setNotice(null)
      setTriage(null)
      setStreaming(true)
      setMessages((prev) => [...prev, { id: userId, role: 'user', content: message }])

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
          } else if (event === 'redacted') {
            setMessages((prev) =>
              prev.map((m) => (m.id === userId ? { ...m, content: data.message } : m)),
            )
            setNotice(redactionNotice(data.kinds))
          } else if (event === 'retract') {
            // The answer failed the groundedness check; a checked one is streamed next.
            setMessages((prev) => prev.filter((m) => m.id !== assistantId))
            setActivity('Double-checking the answer')
          } else if (event === 'approval') {
            setPendingApproval(data)
          } else if (event === 'triage') {
            setTriage(data)
          } else if (event === 'tool_call') {
            setActivity(toolLabel(data.name))
          } else if (event === 'tool_result') {
            setMessages((prev) => [
              ...prev,
              {
                id: crypto.randomUUID(),
                role: 'tool',
                name: data.name,
                content: data.content,
              },
            ])
          } else if (event === 'sources') {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, sources: data.sources } : m)),
            )
          } else if (event === 'done' && data.message_id) {
            // The answer's id on the server: needed to rate it.
            const serverId = data.message_id
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, id: serverId, rateable: true } : m)),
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
    [streaming, pendingApproval, threadId],
  )

  const rate = useCallback(
    async (messageId: string, score: Rating) => {
      const setRating = (feedback: Rating | null | undefined) =>
        setMessages((prev) => prev.map((m) => (m.id === messageId ? { ...m, feedback } : m)))
      const previous = messages.find((m) => m.id === messageId)?.feedback
      setRating(score)
      try {
        await sendFeedback(threadId, messageId, score)
      } catch (err) {
        setRating(previous)
        setError(err instanceof Error ? err.message : 'Could not save your rating.')
      }
    },
    [messages, threadId],
  )

  const newConversation = useCallback(() => {
    abortRef.current?.abort()
    setMessages([])
    setError(null)
    setTriage(null)
    setPendingApproval(null)
    setThreadId(startNewThread())
  }, [])

  const forget = useCallback(async () => {
    try {
      await forgetMe()
      setNotice('Done. Resolve no longer remembers you from earlier conversations.')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not forget you.')
    }
  }, [])

  return {
    threadId,
    messages,
    streaming,
    activity,
    error,
    triage,
    pendingApproval,
    notice,
    send,
    rate,
    newConversation,
    forget,
  }
}
