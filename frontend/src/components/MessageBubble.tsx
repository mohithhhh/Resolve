import { toolLabel } from '../lib/useChat'
import type { ChatMessage, Rating } from '../lib/types'
import { CitedText, SourceList } from './Citations'
import { FeedbackButtons } from './FeedbackButtons'

export function MessageBubble({
  message,
  onRate,
}: {
  message: ChatMessage
  onRate?: (messageId: string, score: Rating) => void
}) {
  if (message.role === 'tool') {
    return (
      <details className="mx-auto w-full max-w-md text-xs text-slate-500">
        <summary className="cursor-pointer select-none text-center">
          {toolLabel(message.name ?? 'tool')} · done
        </summary>
        <pre className="mt-1 whitespace-pre-wrap rounded-md bg-slate-100 p-2 font-mono">
          {message.content}
        </pre>
      </details>
    )
  }

  const isUser = message.role === 'user'
  return (
    <div className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}>
      <div
        className={`max-w-[80%] whitespace-pre-wrap rounded-2xl px-4 py-2 text-sm leading-relaxed ${
          isUser ? 'bg-indigo-600 text-white' : 'bg-white text-slate-800 ring-1 ring-slate-200'
        }`}
      >
        {isUser ? message.content : <CitedText text={message.content} />}
        {!isUser && message.sources && message.sources.length > 0 && (
          <SourceList sources={message.sources} />
        )}
      </div>
      {!isUser && message.rateable && onRate && (
        <FeedbackButtons value={message.feedback} onRate={(score) => onRate(message.id, score)} />
      )}
    </div>
  )
}
