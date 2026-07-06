import { useEffect, useMemo, useState } from 'react'
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
} from 'd3-force'
import { api } from './api.js'

const W = 800
const H = 620

function shortLabel(id) {
  const base = id.split('/').pop()
  return base.length > 24 ? base.slice(0, 22) + '…' : base
}

// static layout: run the simulation to convergence up front, render once
function layout(nodes, edges, { spread }) {
  const ns = nodes.map((n) => ({ ...n }))
  const es = edges.map((e) => ({ ...e }))
  const sim = forceSimulation(ns)
    .force('link', forceLink(es).id((n) => n.id).distance(spread).strength(0.4))
    .force('charge', forceManyBody().strength(-160))
    .force('center', forceCenter(W / 2, H / 2))
    .force('collide', forceCollide().radius((n) => n.r + 14))
    .force('x', forceX(W / 2).strength(0.06))
    .force('y', forceY(H / 2).strength(0.08))
    .stop()
  sim.tick(300)
  for (const n of ns) {
    n.x = Math.max(30, Math.min(W - 30, n.x))
    n.y = Math.max(24, Math.min(H - 24, n.y))
  }
  return { nodes: ns, edges: es }
}

export default function GraphView({ repo, onOpenFile }) {
  const [data, setData] = useState(null) // /api/graph payload
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  const load = (file = null) => {
    setLoading(true)
    setError(null)
    api
      .graph(repo, file)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    if (repo) load()
    else setData(null)
  }, [repo]) // eslint-disable-line react-hooks/exhaustive-deps

  const drilled = data?.level === 'file'

  const positioned = useMemo(() => {
    if (!data) return null
    const connected = new Set()
    for (const e of data.edges) {
      connected.add(e.source)
      connected.add(e.target)
    }
    // isolated nodes turn the repo view into a dot cloud — drop them there,
    // but keep them in the single-file view where the set is small
    const visible = drilled
      ? data.nodes
      : data.nodes.filter((n) => connected.has(n.id))
    const sized = visible.map((n) => ({
      ...n,
      r: drilled ? 10 : 6 + Math.min(14, Math.sqrt(n.chunks ?? 1) * 2.2),
    }))
    return {
      hidden: data.nodes.length - visible.length,
      ...layout(sized, data.edges, { spread: drilled ? 120 : 150 }),
    }
  }, [data, drilled])

  const clickNode = (n) => {
    if (drilled) {
      onOpenFile(data.file, { start: n.start_line, end: n.end_line })
    } else {
      onOpenFile(n.id, null)
      load(n.id)
    }
  }

  if (!repo) return null
  if (error) return <div className="graph-empty">Could not load graph: {error}</div>
  if (loading || !positioned) return <div className="graph-empty"><span className="spinner" /></div>

  const maxW = Math.max(1, ...positioned.edges.map((e) => e.weight))

  return (
    <div className="graph">
      <div className="graph-bar">
        {drilled ? (
          <>
            <button className="graph-back" onClick={() => load()}>← all files</button>
            <span className="graph-title" title={data.file}>{data.file}</span>
          </>
        ) : (
          <span className="graph-hint">
            calls between files — click a node to open it and see inside
            {positioned.hidden > 0 && ` · ${positioned.hidden} isolated files hidden`}
          </span>
        )}
      </div>

      {positioned.nodes.length === 0 ? (
        <div className="graph-empty">no resolved call relationships in this {drilled ? 'file' : 'repo'}</div>
      ) : (
        <svg className="graph-svg" viewBox={`0 0 ${W} ${H}`}>
          <defs>
            <marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M0,0 L8,4 L0,8 z" fill="var(--accent-dim)" />
            </marker>
          </defs>
          {positioned.edges.map((e, i) => (
            <line
              key={i}
              x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
              stroke="var(--accent-dim)"
              strokeOpacity={0.25 + 0.55 * (e.weight / maxW)}
              strokeWidth={1 + 1.5 * (e.weight / maxW)}
              markerEnd="url(#arrow)"
            />
          ))}
          {positioned.nodes.map((n) => (
            <g
              key={n.id}
              className="graph-node"
              transform={`translate(${n.x},${n.y})`}
              onClick={() => clickNode(n)}
            >
              <title>
                {n.id}
                {n.chunks != null ? ` · ${n.chunks} chunks` : ''}
                {n.kind ? ` · ${n.kind}` : ''}
              </title>
              <circle r={n.r} className={n.kind === 'class' ? 'graph-dot-class' : 'graph-dot'} />
              <text y={n.r + 12}>{shortLabel(n.label)}</text>
            </g>
          ))}
        </svg>
      )}
    </div>
  )
}
