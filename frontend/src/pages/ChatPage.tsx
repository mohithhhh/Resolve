import { useEffect, useRef, useState } from 'react'
import { ApprovalNotice } from '../components/ApprovalNotice'
import { Composer } from '../components/Composer'
import { DemoPanel } from '../components/DemoPanel'
import { MessageBubble } from '../components/MessageBubble'
import { TriageBanner } from '../components/TriageBanner'
import { fetchDemo, type DemoInfo } from '../lib/api'
import { useChat } from '../lib/useChat'

const SUGGESTIONS = [
  'Can I get a refund on a yearly plan?',
  'I am ava@acme.test. What is the status of order NW-1001?',
  'How do I set up single sign-on?',
]

export function ChatPage() {
  const {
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
  } = useChat()
  const bottomRef = useRef<HTMLDivElement>(null)
  const [demo, setDemo] = useState<DemoInfo | null>(null)

  useEffect(() => {
    fetchDemo()
      .then(setDemo)
      .catch(() => setDemo(null))
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, activity, pendingApproval])

  return (
    <div className="flex h-full flex-col bg-slate-50">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div>
          <h1 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            Northwind Cloud Support
            {demo?.enabled && (
              <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700">
                Demo
              </span>
            )}
          </h1>
          <p className="text-xs text-slate-500">Powered by Resolve</p>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={() => {
              if (
                window.confirm('Forget your email and earlier questions from past conversations?')
              )
                void forget()
            }}
            className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            Forget me
          </button>
          <a
            href="#/admin"
            className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            Approvals
          </a>
          <a
            href="#/dashboard"
            className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            Dashboard
          </a>
          <button
            onClick={newConversation}
            className="rounded-lg px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100"
          >
            New conversation
          </button>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-3 overflow-y-auto p-4">
        {messages.length === 0 && demo?.enabled && <DemoPanel demo={demo} onTry={send} />}
        {messages.length === 0 && !demo?.enabled && (
          <div className="m-auto text-center">
            <p className="mb-3 text-sm text-slate-500">Hi! How can we help today?</p>
            <div className="flex flex-wrap justify-center gap-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => send(s)}
                  className="rounded-full bg-white px-3 py-1.5 text-xs text-slate-700 ring-1 ring-slate-200 hover:ring-indigo-400"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m) => (
          <MessageBubble key={m.id} message={m} onRate={rate} />
        ))}
        {triage && <TriageBanner triage={triage} />}
        {pendingApproval && <ApprovalNotice approval={pendingApproval} />}
        {streaming && (
          <p className="text-xs text-slate-400" aria-live="polite">
            {activity ?? 'Typing…'}
          </p>
        )}
        {notice && (
          <p role="status" className="rounded-lg bg-slate-100 px-3 py-2 text-sm text-slate-600">
            {notice}
          </p>
        )}
        {error && (
          <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
            {error}
          </p>
        )}
        <div ref={bottomRef} />
      </main>

      <div className="mx-auto w-full max-w-3xl">
        <Composer
          disabled={streaming || pendingApproval !== null}
          lockedMessage={
            pendingApproval && 'Waiting for the billing team to decide on your refund…'
          }
          onSend={send}
        />
      </div>
    </div>
  )
}
