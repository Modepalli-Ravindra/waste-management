import { useState } from 'react'
import LandingPage from './components/LandingPage'
import AuthModal from './components/AuthModal'
import Dashboard from './components/Dashboard'

const SESSION_KEY = 'ecosort_session'

export default function App() {
  const [user, setUser] = useState(() => {
    try {
      const raw = localStorage.getItem(SESSION_KEY)
      return raw ? JSON.parse(raw) : null
    } catch {
      return null
    }
  })

  const [authMode, setAuthMode] = useState(null)

  function handleAuthSuccess(loggedInUser) {
    localStorage.setItem(SESSION_KEY, JSON.stringify(loggedInUser))
    setUser(loggedInUser)
    setAuthMode(null)
  }

  function handleLogout() {
    localStorage.removeItem(SESSION_KEY)
    setUser(null)
  }

  if (user) {
    return <Dashboard user={user} onLogout={handleLogout} />
  }

  if (authMode) {
    return (
      <AuthModal
        mode={authMode}
        onSwitchMode={(nextMode) => setAuthMode(nextMode)}
        onClose={() => setAuthMode(null)}
        onSuccess={handleAuthSuccess}
      />
    )
  }

  return <LandingPage onOpenAuth={(mode) => setAuthMode(mode)} />
}
