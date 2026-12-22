export type Role = 'user' | 'assistant' | 'tool'

/** A help-center article an answer cites as [number]. */
export interface Source {
  number: number
  title: string
  section: string
  source: string
}

export interface ChatMessage {
  id: string
  role: Role
  content: string
  /** Tool name, for tool messages. */
  name?: string | null
  /** Articles an assistant answer cites. */
  sources?: Source[]
}

export type Route = 'knowledge' | 'account' | 'action'

/** The supervisor's structured decision for the latest message. */
export interface Triage {
  route: Route
  intent: string
  sentiment: 'positive' | 'neutral' | 'negative' | 'frustrated'
  escalate: boolean
  reason: string
}

export type StreamEvent =
  | { event: 'token'; data: { text: string } }
  | { event: 'tool_call'; data: { name: string } }
  | { event: 'tool_result'; data: { name: string; content: string } }
  | { event: 'triage'; data: Triage }
  | { event: 'route'; data: { agent: Route } }
  | { event: 'sources'; data: { sources: Source[] } }
  | { event: 'error'; data: { message: string } }
  | { event: 'done'; data: Record<string, never> }
