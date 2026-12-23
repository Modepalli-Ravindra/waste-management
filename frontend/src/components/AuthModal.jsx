import { useState } from 'react'
import { motion } from 'framer-motion'
import { ArrowLeft, Check, Eye, EyeOff } from 'lucide-react'

const USERS_KEY = 'ecosort_users'

const PASSWORD_RULES = [
  { id: 'len', label: 'At least 8 characters', test: (p) => p.length >= 8 },
  { id: 'upper', label: 'One uppercase letter (A–Z)', test: (p) => /[A-Z]/.test(p) },
  { id: 'lower', label: 'One lowercase letter (a–z)', test: (p) => /[a-z]/.test(p) },
  { id: 'num', label: 'One number (0–9)', test: (p) => /[0-9]/.test(p) },
]

export default function AuthModal({ mode, onSwitchMode, onClose, onSuccess }) {
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [showConfirm, setShowConfirm] = useState(false)
  const [error, setError] = useState('')

  function switchTab(nextMode) {
    setError('')
    setPassword('')
    setConfirmPassword('')
    onSwitchMode(nextMode)
  }

  function handleSubmit(e) {
    e.preventDefault()
    setError('')

    const cleanEmail = email.trim().toLowerCase()
    if (!cleanEmail || !password) {
      setError('Email and password are required.')
      return
    }

    const users = JSON.parse(localStorage.getItem(USERS_KEY) || '[]')

    if (mode === 'register') {
      if (!name.trim()) {
        setError('Full name is required to register.')
        return
      }
      const failedRule = PASSWORD_RULES.find((r) => !r.test(password))
      if (failedRule) {
        setError(`Password requirement not met: ${failedRule.label}.`)
        return
      }
      if (password !== confirmPassword) {
        setError('Password and Confirm Password do not match.')
        return
      }
      if (users.some((u) => u.email === cleanEmail)) {
        setError('An account with this email already exists. Please switch to Login.')
        return
      }
      const newUser = { name: name.trim(), email: cleanEmail, password }
      localStorage.setItem(USERS_KEY, JSON.stringify([...users, newUser]))
      onSuccess({ name: newUser.name, email: newUser.email })
      return
    }

    const matched = users.find((u) => u.email === cleanEmail && u.password === password)
    if (!matched) {
      setError('Invalid email or password. Please register first if you are a new user.')
      return
    }
    onSuccess({ name: matched.name, email: matched.email })
  }

  return (
    <div className="auth-page">
      <img src="/hero-bg.jpg" alt="" className="auth-bg-image" />
      <div className="auth-bg-scrim" />

      <div className="auth-topbar">
        <button type="button" className="btn btn-ghost" onClick={onClose}>
          <ArrowLeft size={16} /> Back
        </button>
      </div>

      <motion.div
        className="auth-card"
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25 }}
      >
        <div className="auth-toggle">
          <button
            type="button"
            className={`auth-toggle-btn ${mode === 'login' ? 'active' : ''}`}
            onClick={() => switchTab('login')}
          >
            Login
          </button>
          <button
            type="button"
            className={`auth-toggle-btn ${mode === 'register' ? 'active' : ''}`}
            onClick={() => switchTab('register')}
          >
            Register
          </button>
        </div>

        <h2>{mode === 'login' ? 'Welcome back' : 'Create operator account'}</h2>
        <p className="sub">
          {mode === 'login'
            ? 'Sign in to open the waste detection and segregation workspace.'
            : 'Register to access real-time detection, camera streaming, and audit logs.'}
        </p>

        {error && <div className="alert alert-error">{error}</div>}

        <form onSubmit={handleSubmit}>
          {mode === 'register' && (
            <div className="field">
              <label htmlFor="auth-name">Full Name</label>
              <input
                id="auth-name"
                type="text"
                placeholder="Alex Morgan"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
          )}

          <div className="field">
            <label htmlFor="auth-email">Email Address</label>
            <input
              id="auth-email"
              type="email"
              placeholder="operator@ecosort.io"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>

          <div className="field">
            <label htmlFor="auth-password">Password</label>
            <div className="input-wrap">
              <input
                id="auth-password"
                type={showPassword ? 'text' : 'password'}
                placeholder={mode === 'register' ? 'Create a strong password' : 'Enter your password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
              <button
                type="button"
                className="eye-btn"
                onClick={() => setShowPassword((v) => !v)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>
          </div>

          {mode === 'register' && (
            <>
              {password.length > 0 && (
                <div className="pw-rules">
                  {PASSWORD_RULES.map((rule) => {
                    const passed = rule.test(password)
                    return (
                      <div key={rule.id} className={`pw-rule ${passed ? 'ok' : ''}`}>
                        <Check size={13} />
                        <span>{rule.label}</span>
                      </div>
                    )
                  })}
                </div>
              )}

              <div className="field">
                <label htmlFor="auth-confirm">Confirm Password</label>
                <div className="input-wrap">
                  <input
                    id="auth-confirm"
                    type={showConfirm ? 'text' : 'password'}
                    placeholder="Re-enter your password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                  />
                  <button
                    type="button"
                    className="eye-btn"
                    onClick={() => setShowConfirm((v) => !v)}
                    aria-label={showConfirm ? 'Hide confirm password' : 'Show confirm password'}
                  >
                    {showConfirm ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>
            </>
          )}

          <button type="submit" className="btn btn-primary" style={{ width: '100%', marginTop: 8 }}>
            {mode === 'login' ? 'Sign In' : 'Create Account'}
          </button>
        </form>
      </motion.div>
    </div>
  )
}
