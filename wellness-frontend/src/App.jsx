import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import './index.css';

// Configurable API base URL with safe optional chaining
const API_BASE_URL = import.meta.env?.VITE_API_URL || 'http://127.0.0.1:8000';

const PROFILE_KEY = 'wellness_profile';
const SESSION_TTL_MS = 24 * 60 * 60 * 1000; // how long a saved session lasts (24 hours)
const EMPTY_PROFILE = { userId: '', age: '', weight: '', injuries: 'None', goals: '' };

// ---------------------------------------------------------
// Helpers (outside the component so they are created once)
// ---------------------------------------------------------
function loadSavedProfile() {
  try {
    const raw = localStorage.getItem(PROFILE_KEY);
    if (!raw) return null;
    const { profile, savedAt } = JSON.parse(raw);
    const fresh = savedAt && Date.now() - savedAt < SESSION_TTL_MS;
    if (!fresh || !profile?.userId || !profile.age || !profile.weight) {
      localStorage.removeItem(PROFILE_KEY); // expired or from the old format
      return null;
    }
    return profile;
  } catch {
    return null;
  }
}

function persistProfile(profile) {
  try {
    localStorage.setItem(PROFILE_KEY, JSON.stringify({ profile, savedAt: Date.now() }));
  } catch {
    /* storage unavailable (private mode, quota): the app still works, just without memory */
  }
}

// Never throws: always resolves to { ok: true } or { ok: false, error }
async function saveProfile(profile) {
  try {
    const response = await fetch(`${API_BASE_URL}/api/save-profile`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(profile),
    });
    if (!response.ok) {
      const errBody = await response.json().catch(() => ({}));
      throw new Error(errBody.detail || `Server responded with ${response.status}`);
    }
    return { ok: true };
  } catch (error) {
    console.error('Profile save failed:', error);
    return { ok: false, error: error.message };
  }
}

export default function App() {
  const [profile, setProfile] = useState(() => loadSavedProfile() || EMPTY_PROFILE);
  // Returning users skip the form entirely
  const [screen, setScreen] = useState(() => (loadSavedProfile() ? 'chat' : 'onboarding'));
  const [messages, setMessages] = useState(() => {
    const saved = loadSavedProfile();
    return saved
      ? [{ sender: 'ai', text: `Welcome back, **${saved.userId}**! Ask me anything about your fitness or diet targets.` }]
      : [];
  });
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [loadingStatus, setLoadingStatus] = useState('Thinking...');
  const chatEndRef = useRef(null);
  const savePromiseRef = useRef(null); // the in-flight (or last) profile save
  // Last profile the user actually confirmed. Null until they have entered the chat once.
  const [committedProfile, setCommittedProfile] = useState(() => loadSavedProfile());

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  // Wake the server and the database while the user is still filling in the form,
  // so a cold start is paid here instead of on their first click.
  useEffect(() => {
    fetch(`${API_BASE_URL}/health/db`).catch(() => {});
  }, []);

  const handleOnboardingSubmit = (e) => {
    e.preventDefault();
    if (!profile.userId || !profile.age || !profile.weight) {
      alert("Please fill out the required fields!");
      return;
    }

    persistProfile(profile);
    setCommittedProfile(profile);

    // Save in the background and enter the chat immediately.
    const pending = saveProfile(profile);
    savePromiseRef.current = pending;

    setMessages([{ sender: 'ai', text: `Welcome **${profile.userId}**! Your profile is loaded. Ask me anything about your fitness or diet targets!` }]);
    setScreen('chat');

    pending.then((result) => {
      if (!result.ok && savePromiseRef.current === pending) {
        setMessages(prev => [...prev, {
          sender: 'ai',
          text: `⚠️ **Couldn't save your profile.** (${result.error}). I'll try again when you send your first message.`,
        }]);
      }
    });
  };

  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;

    const userMessage = input;
    setInput('');
    setMessages(prev => [...prev, { sender: 'user', text: userMessage }]);
    setIsLoading(true);
    setLoadingStatus('Thinking...');

    try {
      // The backend rejects chat for unknown users, so make sure the profile save finished.
      let saved = savePromiseRef.current ? await savePromiseRef.current : { ok: true };
      if (!saved.ok) {
        savePromiseRef.current = saveProfile(profile); // one retry
        saved = await savePromiseRef.current;
      }
      if (!saved.ok) {
        setMessages(prev => [...prev, { sender: 'ai', text: `❌ Your profile couldn't be saved: ${saved.error}` }]);
        return;
      }

      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_id: profile.userId,
          user_message: userMessage
        }),
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        const detail = errBody.detail || `Server responded with ${response.status}`;
        setMessages(prev => [...prev, { sender: 'ai', text: `❌ ${detail}` }]);
        return;
      }

      const data = await response.json();
      setMessages(prev => [...prev, { sender: 'ai', text: data.plan_markdown }]);
    } catch (error) {
      setMessages(prev => [...prev, { sender: 'ai', text: "❌ Connection error. Is the backend reachable?" }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleBackToChat = () => {
    setProfile(committedProfile); // discard unsaved edits
    setScreen('chat');
  };

  const handleLogout = () => {
    try { localStorage.removeItem(PROFILE_KEY); } catch { /* ignore */ }
    savePromiseRef.current = null;
    setCommittedProfile(null);
    setMessages([]);
    setInput('');
    setProfile(EMPTY_PROFILE);
    setScreen('onboarding');
  };

  const handleClearHistory = () => {
    if (window.confirm("Purge conversational matrix log data?")) {
      setMessages([]);
    }
  };

  if (screen === 'onboarding') {
    return (
      <div className="matrix-container">
        <div className="wellness-card">
          {committedProfile && (
            <button type="button" onClick={handleBackToChat} className="back-btn" style={{ marginBottom: '12px' }}>
              ← Back to chat
            </button>
          )}
          <div style={{ textAlign: 'center' }}>
            <div className="header-badge">🧬</div>
            <h2 className="matrix-title">Setup Your Engine</h2>
            <p className="matrix-subtitle">Gathering your metrics to synchronize the multi-agent wellness matrix.</p>
          </div>

          <form onSubmit={handleOnboardingSubmit}>
            <div className="form-group">
              <label className="matrix-label">User ID / Name</label>
              <input type="text" required className="matrix-input" placeholder="e.g. ankur" value={profile.userId} onChange={e => setProfile({...profile, userId: e.target.value})} />
            </div>

            <div className="form-row form-group">
              <div>
                <label className="matrix-label">Age</label>
                <input type="number" required className="matrix-input" placeholder="24" value={profile.age} onChange={e => setProfile({...profile, age: e.target.value})} />
              </div>
              <div>
                <label className="matrix-label">Weight (KG)</label>
                <input type="number" required className="matrix-input" placeholder="61" value={profile.weight} onChange={e => setProfile({...profile, weight: e.target.value})} />
              </div>
            </div>

            <div className="form-group">
              <label className="matrix-label">Injuries / Medical Conditions</label>
              <input type="text" className="matrix-input" placeholder="e.g. none, lower back stiffness" value={profile.injuries} onChange={e => setProfile({...profile, injuries: e.target.value})} />
            </div>

            <div className="form-group">
              <label className="matrix-label">Primary Wellness Goals</label>
              <textarea className="matrix-textarea" placeholder="What target benchmarks are we optimizing?" value={profile.goals} onChange={e => setProfile({...profile, goals: e.target.value})} />
            </div>

            <button type="submit" className="matrix-btn">
              <span>Initialize Agent Mesh</span> <span>⚡</span>
            </button>
          </form>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-layout">
      {/* Sidebar Core Context Display */}
      <aside className="chat-sidebar">
        <div className="sidebar-header">
          <div className="status-dot" />
          <h1 className="sidebar-title">A.I. Core Matrix</h1>
        </div>

        <div className="metric-box">
          <span className="metric-box-label">Active Subject</span>
          <span className="metric-box-value active-user">{profile.userId}</span>
        </div>

        <div className="form-row">
          <div className="metric-box">
            <span className="metric-box-label">Age Vector</span>
            <span className="metric-box-value">{profile.age} yrs</span>
          </div>
          <div className="metric-box">
            <span className="metric-box-label">Mass Index</span>
            <span className="metric-box-value">{profile.weight} KG</span>
          </div>
        </div>

        <div className="metric-box">
          <span className="metric-box-label">Risk Factors</span>
          <span className="metric-box-value" style={{ color: '#fbbf24', fontSize: '12px' }}>{profile.injuries}</span>
        </div>

        <div className="metric-box" style={{ flex: 1, minHeight: '80px' }}>
          <span className="metric-box-label">Directives</span>
          <span className="metric-box-value" style={{ fontSize: '12px', color: '#cbd5e1' }}>{profile.goals || "None."}</span>
        </div>

        <button onClick={handleClearHistory} className="purge-btn">
          Purge Chat Memory
        </button>

        <button onClick={handleLogout} className="purge-btn">
          Log Out
        </button>
      </aside>

      {/* Main Terminal Chat Canvas */}
      <div className="chat-main">
        <header className="chat-header">
          <button onClick={() => setScreen('onboarding')} className="back-btn">
            ← Modify Profile
          </button>
          <span style={{ fontSize: '11px', color: '#64748b', fontFamily: 'monospace' }}>
            NODE: <span style={{ color: '#10b981', fontWeight: 'bold' }}>ONLINE</span>
          </span>
        </header>

        <main className="chat-messages-container">
          {messages.map((msg, index) => (
            <div key={index} className={`message-row ${msg.sender === 'user' ? 'user' : 'ai'}`}>
              <div className="bubble">
                {msg.sender === 'user' ? (
                  <span style={{ fontWeight: '600' }}>{msg.text}</span>
                ) : (
                  <div className="prose">
                    <ReactMarkdown>{msg.text}</ReactMarkdown>
                  </div>
                )}
              </div>
            </div>
          ))}

          {isLoading && (
            <div className="message-row ai">
              <div className="loading-bubble">
                <span className="status-dot animate-pulse" />
                <span>{loadingStatus}</span>
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </main>

        <footer className="chat-footer">
          <form onSubmit={handleSendMessage} className="input-form">
            <input
              type="text"
              value={input}
              disabled={isLoading}
              onChange={e => setInput(e.target.value)}
              placeholder="Request micro-adjustments, workout protocols, or dietary splits..."
              className="chat-input"
            />
            <button type="submit" disabled={isLoading || !input.trim()} className="transmit-btn">
              Transmit
            </button>
          </form>
        </footer>
      </div>
    </div>
  );
}
