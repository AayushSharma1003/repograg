import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import FileTree from './FileTree.jsx'
import Chat from './Chat.jsx'
import CodeViewer from './CodeViewer.jsx'
import AddRepo from './AddRepo.jsx'
import GraphView from './GraphView.jsx'

// px minimums so a careless drag can't collapse a panel
const MIN_TREE = 150
const MIN_CODE = 380
const MIN_CHAT = 280
const HANDLE_W = 5

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), Math.max(lo, hi))

function usePanelWidth(key, fallback) {
  const [w, setW] = useState(() => {
    const saved = Number(sessionStorage.getItem(key))
    return saved > 0 ? saved : fallback
  })
  useEffect(() => sessionStorage.setItem(key, String(w)), [key, w])
  return [w, setW]
}

export default function App() {
  const [repos, setRepos] = useState([])
  const [repo, setRepo] = useState(null)
  const [files, setFiles] = useState([])
  const [activeFile, setActiveFile] = useState(null) // {path, content}
  const [highlight, setHighlight] = useState(null) // {start, end}
  const [error, setError] = useState(null)
  const fileCache = useRef(new Map())

  const [treeW, setTreeW] = usePanelWidth('repograg.treeW', 230)
  const [chatW, setChatW] = usePanelWidth('repograg.chatW', 420)
  const [dragging, setDragging] = useState(null) // 'tree' | 'chat' | null
  const [rightTab, setRightTab] = useState('chat') // 'chat' | 'graph'
  const panesRef = useRef(null)

  const startDrag = useCallback(
    (which) => (e) => {
      e.preventDefault()
      const startX = e.clientX
      const startTree = treeW
      const startChat = chatW
      const total = panesRef.current?.offsetWidth ?? window.innerWidth
      const spare = total - MIN_CODE - 2 * HANDLE_W
      setDragging(which)
      e.currentTarget.setPointerCapture(e.pointerId)

      const onMove = (ev) => {
        const dx = ev.clientX - startX
        if (which === 'tree') {
          setTreeW(clamp(startTree + dx, MIN_TREE, spare - startChat))
        } else {
          setChatW(clamp(startChat - dx, MIN_CHAT, spare - startTree))
        }
      }
      const onUp = () => {
        setDragging(null)
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
      }
      window.addEventListener('pointermove', onMove)
      window.addEventListener('pointerup', onUp)
    },
    [treeW, chatW, setTreeW, setChatW],
  )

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
        <AddRepo
          onReady={(repoId) =>
            api
              .repos()
              .then((r) => {
                setRepos(r)
                setRepo(repoId)
              })
              .catch((e) => setError(`Could not refresh repos: ${e.message}`))
          }
        />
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

      <div
        className={`panes${dragging ? ' panes-dragging' : ''}`}
        ref={panesRef}
        style={{
          gridTemplateColumns: `${treeW}px ${HANDLE_W}px minmax(0, 1fr) ${HANDLE_W}px ${chatW}px`,
        }}
      >
        <aside className="pane pane-tree">
          <div className="pane-title">Files</div>
          <FileTree files={files} activePath={activeFile?.path} onOpen={openFile} />
        </aside>

        <div
          className={`pane-handle${dragging === 'tree' ? ' active' : ''}`}
          onPointerDown={startDrag('tree')}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize file tree"
        />

        <main className="pane pane-code">
          <CodeViewer file={activeFile} highlight={highlight} />
        </main>

        <div
          className={`pane-handle${dragging === 'chat' ? ' active' : ''}`}
          onPointerDown={startDrag('chat')}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize chat"
        />

        <aside className="pane pane-chat">
          <div className="pane-tabs">
            <button
              className={rightTab === 'chat' ? 'tab active' : 'tab'}
              onClick={() => setRightTab('chat')}
            >
              Chat
            </button>
            <button
              className={rightTab === 'graph' ? 'tab active' : 'tab'}
              onClick={() => setRightTab('graph')}
            >
              Graph
            </button>
          </div>
          {/* keep Chat mounted so the conversation survives tab switches */}
          <div className="tab-body" style={{ display: rightTab === 'chat' ? 'flex' : 'none' }}>
            <Chat repo={repo} onCitation={openCitation} />
          </div>
          {rightTab === 'graph' && (
            <div className="tab-body">
              <GraphView repo={repo} onOpenFile={openFile} />
            </div>
          )}
        </aside>
      </div>
    </div>
  )
}
