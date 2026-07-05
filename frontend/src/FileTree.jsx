import { useMemo, useState } from 'react'

function buildTree(paths) {
  const root = { dirs: {}, files: [] }
  for (const p of paths) {
    const parts = p.split('/')
    let node = root
    for (let i = 0; i < parts.length - 1; i++) {
      node.dirs[parts[i]] ??= { dirs: {}, files: [] }
      node = node.dirs[parts[i]]
    }
    node.files.push({ name: parts[parts.length - 1], path: p })
  }
  return root
}

function Dir({ name, node, depth, activePath, onOpen }) {
  const [open, setOpen] = useState(depth < 2)
  return (
    <div>
      <div
        className="tree-row tree-dir"
        style={{ paddingLeft: depth * 14 + 8 }}
        onClick={() => setOpen(!open)}
      >
        <span className="tree-caret">{open ? '▾' : '▸'}</span> {name}
      </div>
      {open && <Children node={node} depth={depth + 1} activePath={activePath} onOpen={onOpen} />}
    </div>
  )
}

function Children({ node, depth, activePath, onOpen }) {
  const dirNames = Object.keys(node.dirs).sort()
  const files = [...node.files].sort((a, b) => a.name.localeCompare(b.name))
  return (
    <>
      {dirNames.map((d) => (
        <Dir key={d} name={d} node={node.dirs[d]} depth={depth} activePath={activePath} onOpen={onOpen} />
      ))}
      {files.map((f) => (
        <div
          key={f.path}
          className={`tree-row tree-file ${f.path === activePath ? 'active' : ''}`}
          style={{ paddingLeft: depth * 14 + 8 }}
          onClick={() => onOpen(f.path)}
          title={f.path}
        >
          {f.name}
        </div>
      ))}
    </>
  )
}

export default function FileTree({ files, activePath, onOpen }) {
  const tree = useMemo(() => buildTree(files), [files])
  if (!files.length) return <div className="tree-empty">no files</div>
  return (
    <div className="tree">
      <Children node={tree} depth={0} activePath={activePath} onOpen={onOpen} />
    </div>
  )
}
