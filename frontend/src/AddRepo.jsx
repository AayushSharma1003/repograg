import { useEffect, useState } from 'react'
import { api } from './api.js'

const RUNNING = new Set(['queued', 'cloning', 'indexing'])
const STATUS_LABEL = { queued: 'queued…', cloning: 'cloning…', indexing: 'indexing…' }

// api.js throws Error('400: {"detail":"…"}') — pull the detail out for display
function errorDetail(message) {
  const body = message.replace(/^\d+:\s*/, '')
  try {
    return JSON.parse(body).detail ?? message
  } catch {
    return message
  }
}

export default function AddRepo({ onReady }) {
  const [url, setUrl] = useState('')
  const [job, setJob] = useState(null) // {job_id?, status, error?, repo_id?}
  const busy = job != null && RUNNING.has(job.status)

  useEffect(() => {
    if (!busy) return
    const jobId = job.job_id
    const timer = setInterval(async () => {
      try {
        const s = await api.indexJob(jobId)
        setJob(s)
        if (s.status === 'done') {
          setUrl('')
          onReady(s.repo_id)
        }
      } catch (e) {
        setJob({ status: 'error', error: errorDetail(e.message) })
      }
    }, 1500)
    return () => clearInterval(timer)
  }, [busy, job?.job_id, onReady])

  const submit = async (e) => {
    e.preventDefault()
    const trimmed = url.trim()
    if (!trimmed || busy) return
    try {
      const { job_id } = await api.indexFromUrl(trimmed)
      setJob({ job_id, status: 'queued' })
    } catch (err) {
      setJob({ status: 'error', error: errorDetail(err.message) })
    }
  }

  return (
    <form className="add-repo" onSubmit={submit}>
      <input
        value={url}
        disabled={busy}
        placeholder="https://github.com/owner/repo"
        onChange={(e) => setUrl(e.target.value)}
        aria-label="GitHub repository URL"
      />
      <button type="submit" disabled={busy || !url.trim()}>
        {busy ? <span className="spinner" /> : 'Index'}
      </button>
      {busy && <span className="add-repo-status">{STATUS_LABEL[job.status]}</span>}
      {job?.status === 'done' && <span className="add-repo-ok">indexed ✓</span>}
      {job?.status === 'error' && (
        <span className="add-repo-error" title={job.error}>
          {job.error}
        </span>
      )}
    </form>
  )
}
