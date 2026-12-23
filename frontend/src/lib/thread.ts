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

const USER_KEY = 'resolve.userId'

/** A random id for this browser, so Resolve can remember the customer across conversations. */
export function currentUserId(): string {
  const existing = localStorage.getItem(USER_KEY)
  if (existing) return existing
  const id = newId()
  localStorage.setItem(USER_KEY, id)
  return id
}
