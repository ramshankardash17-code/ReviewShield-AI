import React, { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { GitFork, Info, RefreshCw, ZoomIn, ZoomOut } from 'lucide-react'
import { api } from '../services/api'
import { NetworkData } from '../types'

export default function NetworkGraphPage() {
  const [limit, setLimit] = useState(50)
  const [minSim, setMinSim] = useState(0.65)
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
    const rightNodes = data.nodes.filter((n) => n.node_type === 'product' || n.node_type === 'category')

    const posMap = new Map<string, { x: number; y: number }>()
    const placeColumn = (list: typeof data.nodes, x: number, jitterX = 0, totalHeight = 620) => {
      const step = Math.max(26, (totalHeight - 80) / Math.max(1, list.length))
      list.forEach((n, idx) => {
        const y = 45 + idx * step
        const offset = jitterX ? ((idx % 3) - 1) * jitterX : 0
        posMap.set(n.id, { x: x + offset, y })
      })
    }

    const totalH = Math.max(540, reviews.length * 18)
    if (reviewers.length > 0) {
      placeColumn(reviewers, 130, 22, totalH)
      placeColumn(reviews, 450, 55, totalH)
      placeColumn(rightNodes, 760, 20, totalH)
    } else {
      // Category - Review - Similarity 2-column spread
      placeColumn(rightNodes, 150, 15, totalH)
      placeColumn(reviews, 540, 95, totalH)
    }
    return { nodes: data.nodes, posMap, svgHeight: totalH }
  }, [data])

  if (data && !data.available) {
    return (
      <div className="space-y-6 max-w-3xl">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Network & Graph Analysis</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            NetworkX relationship and similarity graph.
          </p>
        </div>
        <div className="sa-card p-8 flex items-start gap-3">
          <Info className="h-6 w-6 text-blue-500 shrink-0 mt-0.5" />
          <div className="space-y-2">
            <h2 className="text-base font-semibold">No Records Available for Graph</h2>
            <p className="text-sm text-slate-600 dark:text-slate-300">{data.reason}</p>
          </div>
        </div>
      </div>
    )
  }

  const isCategoryMode = data?.graph_mode === 'category_similarity'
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
            {isCategoryMode
              ? 'NetworkX Category–Review–Similarity graph using observed categories and TF-IDF similarity.'
              : 'NetworkX Reviewer–Review–Product & TF-IDF similarity graph.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex items-center gap-1.5">
            <span>Sampled Reviews:</span>
            <select value={limit} onChange={(e) => setLimit(Number(e.target.value))} className="sa-input w-auto py-1.5 text-xs">
              {[30, 50, 80, 110].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-1.5">
            <span>Similarity ≥</span>
            <select value={minSim} onChange={(e) => setMinSim(Number(e.target.value))} className="sa-input w-auto py-1.5 text-xs">
              {[0.5, 0.65, 0.75, 0.85, 0.95].map((v) => <option key={v} value={v}>{v.toFixed(2)}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => refetch()} className="sa-btn-secondary py-1.5 text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {data?.reason && (
        <div className="flex items-start gap-3 rounded-xl border border-blue-500/30 bg-blue-500/10 px-4 py-3 text-xs">
          <Info className="h-4 w-4 text-blue-400 shrink-0 mt-0.5" />
          <div className="text-slate-700 dark:text-slate-200">{data.reason}</div>
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
        <MetricBox label="Graph Nodes" value={data?.metrics.node_count ?? 0} />
        <MetricBox label="Graph Edges" value={data?.metrics.edge_count ?? 0} />
        <MetricBox label="Similarity Edges" value={data?.metrics.similarity_edge_count ?? 0} />
        <MetricBox label="Connected Components" value={data?.metrics.connected_components ?? 0} />
        <MetricBox label="Communities" value={data?.metrics.community_count ?? 0} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="sa-card p-4 lg:col-span-8 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              {!isCategoryMode && (
                <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-violet-500" /> Reviewer</span>
              )}
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
                {isCategoryMode ? 'Category' : 'Product'}
              </span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-blue-500" /> Review (Low/Mod)</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-rose-500" /> Review (High Risk)</span>
              <span className="inline-flex items-center gap-1.5 text-rose-400">— Similar / Duplicate Edge</span>
            </div>
            <div className="flex gap-1">
              <button type="button" onClick={() => setZoom((z) => Math.max(0.6, z - 0.15))} className="sa-btn-secondary p-1.5" aria-label="Zoom out"><ZoomOut className="h-3.5 w-3.5" /></button>
              <button type="button" onClick={() => setZoom((z) => Math.min(1.8, z + 0.15))} className="sa-btn-secondary p-1.5" aria-label="Zoom in"><ZoomIn className="h-3.5 w-3.5" /></button>
            </div>
          </div>

          <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-slate-950/70 overflow-auto h-[540px]">
            {isLoading ? (
              <div className="h-full flex items-center justify-center text-sm text-slate-400">Building NetworkX graph...</div>
            ) : (
              <svg
                width={900 * zoom}
                height={(positioned.svgHeight || 540) * zoom}
                viewBox={`0 0 900 ${positioned.svgHeight || 540}`}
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
                      strokeWidth={isSim ? 2.2 : highlighted ? 1.8 : 0.9}
                      strokeDasharray={isSim ? '5 3' : undefined}
                      opacity={selectedNodeId && !highlighted ? 0.15 : isSim ? 0.95 : 0.55}
                    />
                  )
                })}

                {positioned.nodes.map((node) => {
                  const pos = positioned.posMap.get(node.id)
                  if (!pos) return null
                  const fill =
                    node.node_type === 'reviewer'
                      ? '#8B5CF6'
                      : node.node_type === 'product' || node.node_type === 'category'
                      ? '#10B981'
                      : (node.risk_score || 0) >= 60
                      ? '#F43F5E'
                      : '#3B82F6'
                  const isSel = selectedNodeId === node.id
                  const radius = node.node_type === 'category' || node.node_type === 'product' ? (isSel ? 12 : 9) : isSel ? 9 : 6
                  return (
                    <g key={node.id} onClick={() => setSelectedNodeId(node.id)} style={{ cursor: 'pointer' }}>
                      <circle cx={pos.x} cy={pos.y} r={radius} fill={fill} stroke={isSel ? '#FFFFFF' : '#0F172A'} strokeWidth={isSel ? 2.5 : 1.5} />
                      <text x={pos.x + 12} y={pos.y + 4} fontSize="10" fill="#CBD5E1">
                        {node.label.slice(0, 26)}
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
                {selectedNode.original_label && (
                  <div className="text-slate-400">
                    Original Label: <span className="font-mono text-slate-200">{selectedNode.original_label}</span> · Prediction: <span className="text-slate-200">{selectedNode.prediction}</span> ({selectedNode.risk_score}/100)
                  </div>
                )}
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
