import { useEffect, useRef, useState } from 'react'
import { api } from './api.js'

const CITATION_RE = /\[([\w./\\-]+\.\w+):(\d+)(?:-(\d+))?\]/g

function AnswerText({ text, onCitation }) {
  const parts = []
  let last = 0
  let m
  CITATION_RE.lastIndex = 0
  while ((m = CITATION_RE.exec(text)) !== null) {
    if (m.index > last) parts.push(text.slice(last, m.index))
    const citation = {
      file_path: m[1],
      start_line: parseInt(m[2], 10),
      end_line: m[3] ? parseInt(m[3], 10) : parseInt(m[2], 10),
    }
    parts.push(
      <button
        key={m.index}
        className="citation"
        onClick={() => onCitation(citation)}
        title={`open ${citation.file_path}`}
      >
        {m[1]}:{m[2]}
        {m[3] ? `–${m[3]}` : ''}
      </button>,
    )
    last = m.index + m[0].length
  }
  if (last < text.length) parts.push(text.slice(last))
  return <div className="answer-text">{parts}</div>
}

function ResultCard({ r, onCitation }) {
  const symbol = r.parent ? `${r.parent}.${r.name}` : r.name || '(module)'
  return (
    <div
      className="result-card"
      onClick={() =>
        onCitation({ file_path: r.file_path, start_line: r.start_line, end_line: r.end_line })
      }
    >
      <div className="result-head">
        <span className="result-loc">
          {r.file_path}:{r.start_line}–{r.end_line}
        </span>
        <span className="result-sources">{r.sources.join('+')}</span>
      </div>
      <div className="result-symbol">
        <span className="result-kind">{r.kind}</span> {symbol}
      </div>
      <pre className="result-snippet">{r.snippet.split('\n').slice(0, 5).join('\n')}</pre>
    </div>
  )
}

export default function Chat({ repo, onCitation }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const scrollRef = useRef(null)

  useEffect(() => setMessages([]), [repo])
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, busy])

  const send = async (e) => {
    e?.preventDefault()
    const q = input.trim()
    if (!q || busy || !repo) return
    setInput('')
    setMessages((m) => [...m, { role: 'user', text: q }])
    setBusy(true)
    try {
      const resp = await api.query(repo, q)
      setMessages((m) => [...m, { role: 'assistant', ...resp }])
    } catch (err) {
      setMessages((m) => [...m, { role: 'assistant', error: err.message }])
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="chat">
      <div className="pane-title">
        Ask the codebase
        {busy && <span className="spinner" />}
      </div>
      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="chat-hint">
            Try: <em>“how are query types classified before retrieval”</em> or{' '}
            <em>“where is add_chunks defined”</em>
          </div>
        )}
        {messages.map((msg, i) =>
          msg.role === 'user' ? (
            <div key={i} className="msg msg-user">
              {msg.text}
            </div>
          ) : (
            <div key={i} className="msg msg-assistant">
              {msg.error ? (
                <div className="msg-error">query failed — {msg.error}</div>
              ) : (
                <>
                  <div className="msg-meta">
                    <span className={`badge badge-${msg.route}`}>{msg.route}</span>
                    {msg.cached && <span className="badge badge-cached">cached</span>}
                    {!msg.dense_available && <span className="badge badge-warn">bm25-only</span>}
                  </div>
                  {msg.answer?.text ? (
                    <AnswerText text={msg.answer.text} onCitation={onCitation} />
                  ) : (
                    !msg.answer_available && (
                      <div className="answer-unavailable">
                        LLM answers disabled (no API key) — showing retrieval results.
                      </div>
                    )
                  )}
                  <div className="results">
                    {msg.results.map((r, j) => (
                      <ResultCard key={j} r={r} onCitation={onCitation} />
                    ))}
                  </div>
                </>
              )}
            </div>
          ),
        )}
      </div>
      <form className="chat-input" onSubmit={send}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="ask about this repo…"
          disabled={busy}
        />
        <button type="submit" disabled={busy || !input.trim()}>
          →
        </button>
      </form>
    </div>
  )
}
