import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity, AudioLines, AudioWaveform, Bot, Check, ChevronDown, CircleHelp,
  Command, Cpu, Headphones, Mic, MicOff, Moon, MoreHorizontal, Plus,
  Radio, Send, Settings2, ShieldCheck, Sparkles, Trash2, Volume2, Waves,
  Wifi, WifiOff, X
} from 'lucide-react'

const WS_URL =
  import.meta.env.VITE_WS_URL || 'ws://127.0.0.1:8000/ws'
const API_URL =  import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

export default function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', text: "Hello! I'm sigma voice, your personal voice assistant( devloped by saurabh). Ask me anything or tap the microphone to talk." }
  ])
  const [input, setInput] = useState('')
  const [connected, setConnected] = useState(false)
  const [engine, setEngine] = useState({ stt: 'loading', llm: 'loading', tts: 'loading' })
  const [status, setStatus] = useState('idle')
  const [recording, setRecording] = useState(false)
  const [muted, setMuted] = useState(false)
  const [showSettings, setShowSettings] = useState(false)
  const [lastTranscript, setLastTranscript] = useState('')
  const wsRef = useRef(null)
  const mediaRef = useRef(null)
  const recorderRef = useRef(null)
  const chunksRef = useRef([])
  const audioQueueRef = useRef([])
  const playingRef = useRef(false)
  const mutedRef = useRef(false)
  const messagesEndRef = useRef(null)

  
  const playNext = useCallback(() => {
    if (playingRef.current || audioQueueRef.current.length === 0 || mutedRef.current) return
    const src = audioQueueRef.current.shift()
    const audio = new Audio(src)
    playingRef.current = true
    audio.onended = () => {
      URL.revokeObjectURL(src)
      playingRef.current = false
      playNext()
    }
    audio.onerror = () => {
      URL.revokeObjectURL(src)
      playingRef.current = false
      playNext()
    }
    audio.play().catch(() => {
      playingRef.current = false
      playNext()
    })
  }, [])
     useEffect(() => {
    mutedRef.current = muted
    if (!muted) playNext()
  }, [muted, playNext])
  const addAssistantToken = useCallback((token) => {
    setMessages(prev => {
      const next = [...prev]
      const last = next[next.length - 1]
      if (last?.role === 'assistant' && last.streaming) {
        next[next.length - 1] = { ...last, text: last.text + token }
      } else {
        next.push({ role: 'assistant', text: token, streaming: true })
      }
      return next
    })
  }, [])

  useEffect(() => {
    const socket = new WebSocket(WS_URL)
    wsRef.current = socket
    socket.onopen = () => setConnected(true)
    socket.onclose = () => { setConnected(false); setStatus('offline') }
    socket.onerror = () => setConnected(false)
    socket.onmessage = async (event) => {
      const data = JSON.parse(event.data)
      if (data.type === 'connected') setStatus('idle')
      if (data.type === 'status') setStatus(data.value)
      if (data.type === 'transcript') setLastTranscript(data.text)
      if (data.type === 'user_message') {
        setMessages(prev => [...prev, { role: 'user', text: data.text }])
      }
      if (data.type === 'token') addAssistantToken(data.text)
      if (data.type === 'audio') {
        const raw = atob(data.data)
        const bytes = new Uint8Array(raw.length)
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
        const url = URL.createObjectURL(new Blob([bytes], { type: data.mime || 'audio/wav' }))
        audioQueueRef.current.push(url)
        playNext()
      }
      if (data.type === 'assistant_done') {
        setMessages(prev => prev.map((m, i) => i === prev.length - 1 && m.role === 'assistant' ? { ...m, streaming: false } : m))
        setStatus('speaking')
        // Wait until browser audio queue has drained before showing idle.
        const wait = () => {
          if (!playingRef.current && audioQueueRef.current.length === 0) setStatus('idle')
          else window.setTimeout(wait, 300)
        }
        window.setTimeout(wait, 300)
      }
      if (data.type === 'memory_reset') {
        setMessages([{ role: 'assistant', text: 'Memory cleared. We can start a fresh conversation.' }])
        setStatus('idle')
      }
      if (data.type === 'warning' || data.type === 'error') {
        setMessages(prev => [...prev, { role: 'notice', text: data.message }])
        setStatus('idle')
      }
    }
    const refreshHealth = () => fetch(`${API_URL}/health`).then(r => r.json()).then(setEngine).catch(() => {})
    refreshHealth()
    const healthTimer = window.setInterval(refreshHealth, 4000)
    return () => { window.clearInterval(healthTimer); socket.close(); if (mediaRef.current) mediaRef.current.getTracks().forEach(t => t.stop()) }
  }, [addAssistantToken, playNext])

  useEffect(() => { messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages, status])

  const sendText = () => {
    const text = input.trim()
    if (!text || !connected || status === 'thinking' || status === 'transcribing') return
    wsRef.current.send(JSON.stringify({ type: 'text', text }))
    setInput('')
  }

  const startRecording = async () => {
    if (!connected) return
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      })
      mediaRef.current = stream
      const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : 'audio/webm'
      const recorder = new MediaRecorder(stream, { mimeType: mime })
      recorderRef.current = recorder
      chunksRef.current = []
      recorder.ondataavailable = e => { if (e.data.size) chunksRef.current.push(e.data) }
      recorder.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: mime })
        if (blob.size && wsRef.current?.readyState === WebSocket.OPEN) {
          setStatus('transcribing')
          wsRef.current.send(await blob.arrayBuffer())
        }
        stream.getTracks().forEach(track => track.stop())
        mediaRef.current = null
      }
      recorder.start(250)
      setRecording(true)
      setStatus('listening')
    } catch (err) {
      setMessages(prev => [...prev, { role: 'notice', text: `Microphone access failed: ${err.message}` }])
    }
  }

  const stopRecording = () => {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
    setRecording(false)
  }

  const resetMemory = () => {
    if (connected) wsRef.current.send(JSON.stringify({ type: 'reset' }))
    audioQueueRef.current.forEach(URL.revokeObjectURL)
    audioQueueRef.current = []
    setMessages([{ role: 'assistant', text: 'Starting a fresh conversation. What would you like to explore?' }])
    setLastTranscript('')
  }

  const statusLabel = {
    idle: 'Ready when you are', listening: 'Listening to you', transcribing: 'Transcribing audio',
    thinking: 'Thinking', speaking: 'Speaking', offline: 'Backend disconnected'
  }[status] || 'Working'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><AudioWaveform size={21}/></div>
          <div><strong>SIGMA<span>AI</span></strong><small>VOICE INTELLIGENCE</small></div>
        </div>
        <button className="new-chat" onClick={resetMemory}><Plus size={17}/> New conversation <span>⌘ K</span></button>
        <div className="side-label">WORKSPACE</div>
        <div className="side-item active"><AudioLines size={17}/> Voice assistant</div>
        <div className="side-item"><Activity size={17}/> Activity monitor <span className="soon">LIVE</span></div>
        <div className="side-label second">SYSTEM</div>
        <div className="engine-list">
          <Engine name="Speech recognition" model="Faster-Whisper · small" state={engine.stt}/>
          <Engine name="Language model" model="Groq · GPT-OSS 20B" state={engine.llm}/>
          <Engine name="Voice synthesis" model="SIGMA · Ahana" state={engine.tts}/>
        </div>
        <div className="sidebar-bottom">
          <div className="privacy"><ShieldCheck size={16}/><span><b>Private by design</b><small>Audio processed by your local backend</small></span></div>
          <button className="profile" onClick={() => setShowSettings(v => !v)}>
            <div className="avatar">M</div><span><b>SIGMA Assistant</b><small>Personal workspace</small></span><MoreHorizontal size={18}/>
          </button>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="crumb">Workspace <span>/</span> <b>Voice assistant</b></div>
          <div className="top-actions">
            <div className={`connection ${connected ? 'online' : 'offline'}`}><i/>{connected ? 'Backend connected' : 'Connecting...'}</div>
            <button className="icon-btn" title="Settings" onClick={() => setShowSettings(v => !v)}><Settings2 size={18}/></button>
          </div>
        </header>

        <section className="conversation-area">
          <div className="hero-heading">
            <div className="eyebrow"><Sparkles size={13}/> YOUR PERSONAL AI</div>
            <h1>Intelligence, <em>in conversation.</em></h1>
            <p>A voice-first assistant that listens, thinks, and responds naturally.</p>
          </div>

          <div className={`orb-wrap ${status}`}>
            <div className="orb-rings"><div className="ring ring-one"/><div className="ring ring-two"/><div className="ring ring-three"/></div>
            <div className="orb-core"><div className="orb-glow"/><AudioWaveform size={43} strokeWidth={1.35}/></div>
            <div className="orb-caption"><span className="pulse-dot"/>{statusLabel}</div>
            <div className="orb-sub">{status === 'listening' ? 'MICROPHONE INPUT ACTIVE' : status === 'thinking' ? 'PROCESSING YOUR REQUEST' : status === 'speaking' ? 'GENERATING VOICE RESPONSE' : 'SIGMA VOICE ENGINE'}</div>
          </div>

          <div className="chat-panel">
            <div className="chat-head"><div><span className="live-dot"/> <b>Conversation</b><small> · Current session</small></div><button className="clear-btn" onClick={resetMemory}><Trash2 size={14}/> Clear chat</button></div>
            <div className="messages">
              {messages.map((m, i) => (
                <div className={`message ${m.role}`} key={i}>
                  {m.role !== 'user' && <div className="message-avatar">{m.role === 'notice' ? <CircleHelp size={15}/> : <AudioWaveform size={15}/>}</div>}
                  <div className="bubble-wrap"><div className="message-meta">{m.role === 'user' ? 'YOU' : m.role === 'notice' ? 'NOTICE' : 'SIGMA AI'}</div><div className="bubble">{m.text}{m.streaming && <span className="typing-cursor"/>}</div></div>
                </div>
              ))}
              <div ref={messagesEndRef}/>
            </div>
            {lastTranscript && <div className="transcript-line"><span>LAST TRANSCRIPTION</span>{lastTranscript}</div>}
            <div className="composer">
              <input value={input} onChange={e => setInput(e.target.value)} onKeyDown={e => e.key === 'Enter' && sendText()} placeholder="Message SIGMA or use your voice..." disabled={!connected}/>
              <button className="send-btn" onClick={sendText} disabled={!input.trim() || !connected}><Send size={17}/></button>
            </div>
            <div className="voice-controls">
              <button className={`mic-button ${recording ? 'recording' : ''}`} onClick={recording ? stopRecording : startRecording} disabled={!connected || status === 'thinking' || status === 'transcribing'}>
                {recording ? <MicOff size={19}/> : <Mic size={19}/>}
                {recording ? 'Stop recording' : 'Talk to SIGMA'}
              </button>
              <span className="hint">{recording ? 'Tap stop when you finish speaking' : 'Press to record · Tap again to send'}</span>
              <button className={`sound-toggle ${muted ? 'muted' : ''}`} onClick={() => setMuted(v => !v)} title={muted ? 'Unmute voice' : 'Mute voice'}><Volume2 size={17}/></button>
            </div>
          </div>
        </section>

        <footer className="footer"><span><ShieldCheck size={13}/> End-to-end local audio pipeline</span><span>WHISPER <i/> GROQ <i/> SIGma EDGE</span></footer>
      </main>

      {showSettings && <div className="settings-popover"><div className="settings-title">Session settings <button onClick={() => setShowSettings(false)}><X size={16}/></button></div><p>Audio output is played through this browser. Your Groq key stays on the Python backend.</p><div className="setting-row"><span>Voice output</span><b>{muted ? 'Muted' : 'Enabled'}</b></div><div className="setting-row"><span>Conversation memory</span><b>Session</b></div><button className="reset-memory" onClick={resetMemory}>Reset conversation memory</button></div>}
    </div>
  )
}

function Engine({ name, model, state }) {
  const ready = state === 'ready'
  return <div className="engine"><div className={`engine-icon ${ready ? 'ready' : ''}`}><Cpu size={15}/></div><div><b>{name}</b><small>{model}</small></div><span className={`engine-state ${ready ? 'ready' : ''}`} title={state}/></div>
}
