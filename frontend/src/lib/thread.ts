const KEY = 'resolve.threadId'

function newId(): string {
  return crypto.randomUUID().replaceAll('-', '')
}

/** The current conversation id, kept in localStorage so it survives a refresh. */
export function currentThreadId(): string {
  const existing = localStorage.getItem(KEY)
  if (existing) return existing
  return startNewThread()
}

export function startNewThread(): string {
  const id = newId()
  localStorage.setItem(KEY, id)
  return id
}
