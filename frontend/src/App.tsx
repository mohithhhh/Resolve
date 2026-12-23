import { useEffect, useState } from 'react'
import { AdminPage } from './pages/AdminPage'
import { ChatPage } from './pages/ChatPage'

function useHash(): string {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    const onChange = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return hash
}

export default function App() {
  return useHash() === '#/admin' ? <AdminPage /> : <ChatPage />
}
