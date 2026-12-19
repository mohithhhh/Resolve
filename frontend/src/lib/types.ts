export type Role = 'user' | 'assistant' | 'tool'

export interface ChatMessage {
  id: string
  role: Role
  content: string
  /** Tool name, for tool messages. */
  name?: string | null
}

export type StreamEvent =
  | { event: 'token'; data: { text: string } }
  | { event: 'tool_call'; data: { name: string } }
  | { event: 'tool_result'; data: { name: string; content: string } }
  | { event: 'error'; data: { message: string } }
  | { event: 'done'; data: Record<string, never> }
