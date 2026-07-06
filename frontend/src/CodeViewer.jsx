import { useEffect, useRef } from 'react'
import Editor from '@monaco-editor/react'

const LANG_BY_EXT = {
  py: 'python', js: 'javascript', jsx: 'javascript', mjs: 'javascript',
  cjs: 'javascript', ts: 'typescript', tsx: 'typescript', json: 'json',
  md: 'markdown', yml: 'yaml', yaml: 'yaml', toml: 'ini', html: 'html',
  css: 'css', txt: 'plaintext', rst: 'plaintext',
}

function languageFor(path) {
  const ext = path.split('.').pop().toLowerCase()
  return LANG_BY_EXT[ext] ?? 'plaintext'
}

export default function CodeViewer({ file, highlight }) {
  const editorRef = useRef(null)
  const monacoRef = useRef(null)
  const decorationsRef = useRef([])

  const applyHighlight = () => {
    const editor = editorRef.current
    const monaco = monacoRef.current
    if (!editor || !monaco) return
    if (!highlight) {
      decorationsRef.current = editor.deltaDecorations(decorationsRef.current, [])
      return
    }
    const range = new monaco.Range(highlight.start, 1, highlight.end, 1)
    decorationsRef.current = editor.deltaDecorations(decorationsRef.current, [
      {
        range,
        options: {
          isWholeLine: true,
          className: 'cited-lines',
          linesDecorationsClassName: 'cited-gutter',
        },
      },
    ])
    editor.revealLineInCenter(highlight.start)
  }

  useEffect(applyHighlight, [highlight, file?.path])

  if (!file) {
    return (
      <div className="viewer-empty">
        <div className="viewer-empty-logo">{'{ }'}</div>
        <p>Pick a file, or click a citation in the chat →</p>
      </div>
    )
  }

  return (
    <div className="viewer">
      <div className="viewer-path">
        {file.path}
        {highlight && (
          <span className="viewer-lines">
            :{highlight.start}–{highlight.end}
          </span>
        )}
      </div>
      <Editor
        height="100%"
        theme="vs-dark"
        path={file.path}
        language={languageFor(file.path)}
        value={file.content}
        onMount={(editor, monaco) => {
          editorRef.current = editor
          monacoRef.current = monaco
          applyHighlight()
        }}
        options={{
          readOnly: true,
          automaticLayout: true, // reflow when the pane is drag-resized
          minimap: { enabled: false },
          fontSize: 13,
          scrollBeyondLastLine: false,
          renderLineHighlight: 'none',
          wordWrap: 'off',
        }}
      />
    </div>
  )
}
