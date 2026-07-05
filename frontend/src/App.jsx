import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import FileTree from './FileTree.jsx'
import Chat from './Chat.jsx'
import CodeViewer from './CodeViewer.jsx'

export default function App() {
  const [repos, setRepos] = useState([])
  const [repo, setRepo] = useState(null)
  const [files, setFiles] = useState([])
  const [activeFile, setActiveFile] = useState(null) // {path, content}
  const [highlight, setHighlight] = useState(null) // {start, end}
  const [error, setError] = useState(null)
  const fileCache = useRef(new Map())

  useEffect(() => {
    api
      .repos()
      .then((r) => {
        setRepos(r)
        if (r.length) setRepo(r[0].id)
      })
      .catch((e) => setError(`Could not load repos: ${e.message}`))
  }, [])

  useEffect(() => {
    if (!repo) return
    setFiles([])
    setActiveFile(null)
    setHighlight(null)
    fileCache.current = new Map()
    api
      .files(repo)
      .then((r) => setFiles(r.files))
      .catch((e) => setError(`Could not list files: ${e.message}`))
  }, [repo])

  const openFile = useCallback(
    async (path, lines = null) => {
      try {
        let file = fileCache.current.get(path)
        if (!file) {
          file = await api.file(repo, path)
          fileCache.current.set(path, file)
        }
        setActiveFile(file)
        setHighlight(lines ? { ...lines, nonce: Date.now() } : null)
        setError(null)
      } catch (e) {
        setError(`Could not open ${path}: ${e.message}`)
      }
    },
    [repo],
  )

  const openCitation = useCallback(
    (citation) => openFile(citation.file_path, { start: citation.start_line, end: citation.end_line }),
    [openFile],
  )

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          Repog<span className="brand-accent">RAG</span>
        </div>
        <div className="tagline">ask questions, get answers with file:line receipts</div>
        <select
          className="repo-select"
          value={repo ?? ''}
          onChange={(e) => setRepo(e.target.value)}
        >
          {repos.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name} · {r.chunks} chunks
            </option>
          ))}
        </select>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <div className="panes">
        <aside className="pane pane-tree">
          <div className="pane-title">Files</div>
          <FileTree files={files} activePath={activeFile?.path} onOpen={openFile} />
        </aside>

        <main className="pane pane-code">
          <CodeViewer file={activeFile} highlight={highlight} />
        </main>

        <aside className="pane pane-chat">
          <Chat repo={repo} onCitation={openCitation} />
        </aside>
      </div>
    </div>
  )
}
