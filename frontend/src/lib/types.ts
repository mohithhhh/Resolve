export type Role = 'user' | 'assistant' | 'tool'

/** A customer's rating of an answer: thumbs up (1) or down (-1). */
export type Rating = 1 | -1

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
  /** Whether the answer can be rated, and the customer's rating. */
  rateable?: boolean
  feedback?: Rating | null
}

/** A refund the conversation is paused on until the billing team decides. */
export interface PendingApproval {
  refund_id: string
  order_id: string
  amount: string
  reason: string
}

export interface ThreadData {
  messages: ChatMessage[]
  pendingApproval: PendingApproval | null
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
  | { event: 'approval'; data: PendingApproval }
  | { event: 'retract'; data: { unsupported: string[] } }
  | { event: 'redacted'; data: { kinds: string[]; message: string } }
  | { event: 'error'; data: { message: string } }
  | { event: 'done'; data: { message_id?: string } }
