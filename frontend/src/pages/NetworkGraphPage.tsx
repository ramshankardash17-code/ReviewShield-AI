import React, { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { GitFork, Info, RefreshCw, ZoomIn, ZoomOut } from 'lucide-react'
import { api } from '../services/api'
import { NetworkData } from '../types'

export default function NetworkGraphPage() {
  const [limit, setLimit] = useState(50)
  const [minSim, setMinSim] = useState(0.8)
  const [zoom, setZoom] = useState(1)
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)

  const { data, isLoading, refetch } = useQuery<NetworkData>({
    queryKey: ['network-graph', limit, minSim],
    queryFn: async () => (await api.get('/network', { params: { limit, min_similarity: minSim } })).data
  })

  const positioned = useMemo(() => {
    if (!data || !data.available) return { nodes: [], posMap: new Map<string, { x: number; y: number }>() }
    const reviewers = data.nodes.filter((n) => n.node_type === 'reviewer')
    const reviews = data.nodes.filter((n) => n.node_type === 'review')
    const products = data.nodes.filter((n) => n.node_type === 'product')

    const posMap = new Map<string, { x: number; y: number }>()
    const placeColumn = (list: typeof data.nodes, x: number, jitterX = 0) => {
      const step = Math.max(32, 520 / Math.max(1, list.length))
      list.forEach((n, idx) => {
        const y = 40 + idx * step
        const offset = jitterX ? ((idx % 3) - 1) * jitterX : 0
        posMap.set(n.id, { x: x + offset, y })
      })
    }

    placeColumn(reviewers, 130, 22)
    placeColumn(reviews, 450, 55)
    placeColumn(products, 770, 22)
    return { nodes: data.nodes, posMap }
  }, [data])

  if (data && !data.available) {
    return (
      <div className="space-y-6 max-w-3xl">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Network & Graph Analysis</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            NetworkX reviewer-review-product relationship graph.
          </p>
        </div>
        <div className="sa-card p-8 space-y-4">
          <div className="flex items-start gap-3">
            <Info className="h-6 w-6 text-blue-500 shrink-0 mt-0.5" />
            <div className="space-y-2">
              <h2 className="text-base font-semibold">Network Graph Unavailable for Current Dataset</h2>
              <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                {data.reason}
              </p>
              <div className="pt-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                  Required Columns to Construct Relationship Graphs
                </div>
                <div className="flex flex-wrap gap-2">
                  {data.required_columns.map((col) => (
                    <code key={col} className="text-xs px-2.5 py-1 rounded bg-slate-100 dark:bg-obsidian-850 border border-slate-200 dark:border-slate-700">
                      {col}
                    </code>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    )
  }

  const selectedNode = data?.nodes.find((n) => n.id === selectedNodeId) || null
  const connectedEdges = (data?.edges || []).filter(
    (e) => e.source === selectedNodeId || e.target === selectedNodeId
  )

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Network & Graph Analysis</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            NetworkX graph connecting Reviewers, Reviews, Products, and TF-IDF similarity links. Every edge reflects stored data.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex items-center gap-1.5">
            <span>Max Reviews:</span>
            <select value={limit} onChange={(e) => setLimit(Number(e.target.value))} className="sa-input w-auto py-1.5 text-xs">
              {[25, 50, 80, 120].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-1.5">
            <span>Similarity ≥</span>
            <select value={minSim} onChange={(e) => setMinSim(Number(e.target.value))} className="sa-input w-auto py-1.5 text-xs">
              {[0.7, 0.8, 0.85, 0.9, 0.95].map((v) => <option key={v} value={v}>{v.toFixed(2)}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => refetch()} className="sa-btn-secondary py-1.5 text-xs">
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
        <MetricBox label="Graph Nodes" value={data?.metrics.node_count ?? 0} />
        <MetricBox label="Graph Edges" value={data?.metrics.edge_count ?? 0} />
        <MetricBox label="Similarity Edges" value={data?.metrics.similarity_edge_count ?? 0} />
        <MetricBox label="Connected Components" value={data?.metrics.connected_components ?? 0} />
        <MetricBox label="Communities" value={data?.metrics.community_count ?? 0} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="sa-card p-4 lg:col-span-8 space-y-3">
          <div className="flex items-center justify-between text-xs">
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-violet-500" /> Reviewer</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-blue-500" /> Review (Low/Mod)</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-rose-500" /> Review (High Risk)</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-emerald-500" /> Product</span>
            </div>
            <div className="flex gap-1">
              <button type="button" onClick={() => setZoom((z) => Math.max(0.6, z - 0.15))} className="sa-btn-secondary p-1.5" aria-label="Zoom out"><ZoomOut className="h-3.5 w-3.5" /></button>
              <button type="button" onClick={() => setZoom((z) => Math.min(1.8, z + 0.15))} className="sa-btn-secondary p-1.5" aria-label="Zoom in"><ZoomIn className="h-3.5 w-3.5" /></button>
            </div>
          </div>

          <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-slate-950/60 overflow-auto h-[520px]">
            {isLoading ? (
              <div className="h-full flex items-center justify-center text-sm text-slate-400">Building NetworkX graph...</div>
            ) : (
              <svg
                width={900 * zoom}
                height={Math.max(520, (positioned.nodes.length * 14)) * zoom}
                viewBox={`0 0 900 ${Math.max(520, positioned.nodes.length * 14)}`}
              >
                {data?.edges.map((edge, idx) => {
                  const p1 = positioned.posMap.get(edge.source)
                  const p2 = positioned.posMap.get(edge.target)
                  if (!p1 || !p2) return null
                  const isSim = edge.relationship === 'SIMILAR_TO'
                  const highlighted = selectedNodeId === edge.source || selectedNodeId === edge.target
                  return (
                    <line
                      key={idx}
                      x1={p1.x}
                      y1={p1.y}
                      x2={p2.x}
                      y2={p2.y}
                      stroke={isSim ? '#F43F5E' : highlighted ? '#60A5FA' : '#334155'}
                      strokeWidth={isSim ? 2 : highlighted ? 1.8 : 1}
                      strokeDasharray={isSim ? '5 3' : undefined}
                      opacity={selectedNodeId && !highlighted ? 0.2 : 0.8}
                    />
                  )
                })}

                {positioned.nodes.map((node) => {
                  const pos = positioned.posMap.get(node.id)
                  if (!pos) return null
                  const fill =
                    node.node_type === 'reviewer'
                      ? '#8B5CF6'
                      : node.node_type === 'product'
                      ? '#10B981'
                      : (node.risk_score || 0) >= 60
                      ? '#F43F5E'
                      : '#3B82F6'
                  const isSel = selectedNodeId === node.id
                  return (
                    <g key={node.id} onClick={() => setSelectedNodeId(node.id)} style={{ cursor: 'pointer' }}>
                      <circle cx={pos.x} cy={pos.y} r={isSel ? 10 : 7} fill={fill} stroke={isSel ? '#FFFFFF' : '#0F172A'} strokeWidth={isSel ? 2.5 : 1.5} />
                      <text x={pos.x + 11} y={pos.y + 4} fontSize="10" fill="#CBD5E1">
                        {node.label.slice(0, 22)}
                      </text>
                    </g>
                  )
                })}
              </svg>
            )}
          </div>
        </div>

        <div className="lg:col-span-4 space-y-5">
          <div className="sa-card p-4 space-y-3">
            <h2 className="text-sm font-semibold flex items-center gap-2">
              <GitFork className="h-4 w-4 text-violet-500" />
              Node Inspector
            </h2>
            {!selectedNode ? (
              <p className="text-xs text-slate-500">Click any node in the graph to inspect connections, degree centrality, and community ID.</p>
            ) : (
              <div className="space-y-2 text-xs">
                <div className="font-semibold text-sm">{selectedNode.label}</div>
                <div className="text-slate-400">
                  Type: <span className="capitalize text-slate-200">{selectedNode.node_type}</span> · Community #{selectedNode.community_id}
                </div>
                <div className="text-slate-400">
                  Degree: {selectedNode.degree} · Centrality: {selectedNode.degree_centrality}
                </div>
                {selectedNode.snippet && (
                  <p className="rounded bg-obsidian-850 p-2 text-slate-300">{selectedNode.snippet}</p>
                )}
                <div className="pt-2">
                  <div className="font-semibold text-slate-400 mb-1">Edges ({connectedEdges.length})</div>
                  <div className="max-h-36 overflow-y-auto space-y-1">
                    {connectedEdges.map((e, i) => (
                      <div key={i} className="text-[11px] text-slate-400">
                        {e.relationship} ({e.weight}) → {e.source === selectedNode.id ? e.target : e.source}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="sa-card p-4 space-y-2.5">
            <h2 className="text-sm font-semibold">Highest Degree Centrality</h2>
            <div className="space-y-2 text-xs">
              {(data?.metrics.top_central_nodes || []).map((n) => (
                <button
                  key={n.id}
                  type="button"
                  onClick={() => setSelectedNodeId(n.id)}
                  className="w-full flex justify-between items-center rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-2 hover:border-blue-500/40"
                >
                  <span className="truncate font-medium">{n.label}</span>
                  <span className="text-blue-400 shrink-0 ml-2">deg {n.degree} ({n.degree_centrality})</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function MetricBox({ label, value }: { label: string; value: number }) {
  return (
    <div className="sa-card p-3">
      <div className="text-slate-500">{label}</div>
      <div className="text-lg font-bold mt-0.5">{value}</div>
    </div>
  )
}
