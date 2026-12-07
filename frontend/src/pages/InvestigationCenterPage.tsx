import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Copy, MessageSquarePlus, Plus, ShieldAlert, Users } from 'lucide-react'
import { api } from '../services/api'
import { InvestigationItem } from '../types'
import { RiskScoreBadge } from '../components/reviews/RiskBadges'

interface SignalsData {
  high_risk_reviews: {
    id: number
    external_review_id: string
    product_name: string
    reviewer_id: string
    rating: number
    risk_score: number
    prediction: string
    review_text: string
  }[]
  duplicate_pairs: {
    review_a_id: number
    review_a_ext: string
    review_b_id: number
    review_b_ext: string
    similarity_score: number
    method: string
    excerpt: string
  }[]
  suspicious_reviewers: {
    id: number
    external_reviewer_id: string
    total_reviews: number
    suspicious_review_count: number
    average_rating: number
    timing_pattern?: string
    extreme_rating_pct?: number
    duplicate_review_count?: number
  }[]
  reviewer_signals_available?: boolean
}

const STATUS_OPTIONS = ['New', 'Under Review', 'Escalated', 'Reviewed', 'Closed']
const HUMAN_DECISIONS = [
  '',
  'Confirmed Genuine',
  'Needs Further Monitoring',
  'Suspicious - Action Recommended',
  'Inconclusive'
]

export default function InvestigationCenterPage() {
  const [selectedInvId, setSelectedInvId] = useState<number | null>(null)
  const [newTitle, setNewTitle] = useState('')
  const [newDesc, setNewDesc] = useState('')
  const [newPriority, setNewPriority] = useState('High')
  const [noteInput, setNoteInput] = useState('')
  const [creating, setCreating] = useState(false)

  const invQuery = useQuery<InvestigationItem[]>({
    queryKey: ['investigations'],
    queryFn: async () => (await api.get('/investigations')).data
  })

  const signalsQuery = useQuery<SignalsData>({
    queryKey: ['investigation-signals'],
    queryFn: async () => (await api.get('/investigations/signals')).data
  })

  const activeCase = (invQuery.data || []).find((c) => c.id === selectedInvId) || invQuery.data?.[0] || null

  const handleCreateCase = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newTitle.trim()) return
    setCreating(true)
    try {
      const res = await api.post<InvestigationItem>('/investigations', {
        title: newTitle.trim(),
        description: newDesc.trim() || undefined,
        priority: newPriority,
        review_ids: (signalsQuery.data?.high_risk_reviews || []).slice(0, 2).map((r) => r.id)
      })
      setNewTitle('')
      setNewDesc('')
      setSelectedInvId(res.data.id)
      invQuery.refetch()
    } finally {
      setCreating(false)
    }
  }

  const handleUpdateCase = async (id: number, patch: Record<string, string>) => {
    await api.patch(`/investigations/${id}`, patch)
    invQuery.refetch()
  }

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeCase || !noteInput.trim()) return
    await api.post(`/investigations/${activeCase.id}/notes`, { note: noteInput.trim() })
    setNoteInput('')
    invQuery.refetch()
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Investigation Center</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Human analyst workspace for triaging high-risk signals, duplicate clusters, and recording human decisions separately from ML predictions.
        </p>
      </div>

      {/* Signal Summary Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="sa-card p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <ShieldAlert className="h-4 w-4 text-rose-500" />
            High-Risk Reviews ({signalsQuery.data?.high_risk_reviews.length || 0})
          </div>
          <div className="space-y-2 max-h-44 overflow-y-auto text-xs">
            {(signalsQuery.data?.high_risk_reviews || []).slice(0, 5).map((r) => (
              <div key={r.id} className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
                <div className="flex justify-between font-medium mb-0.5">
                  <span>{r.external_review_id} · {r.product_name}</span>
                  <RiskScoreBadge score={r.risk_score} />
                </div>
                <p className="text-slate-500 truncate">{r.review_text}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="sa-card p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Copy className="h-4 w-4 text-violet-500" />
            Duplicate / Similar Groups ({signalsQuery.data?.duplicate_pairs.length || 0})
          </div>
          <div className="space-y-2 max-h-44 overflow-y-auto text-xs">
            {(signalsQuery.data?.duplicate_pairs || []).length === 0 ? (
              <p className="text-slate-500">No duplicate pairs detected above threshold.</p>
            ) : (
              signalsQuery.data?.duplicate_pairs.slice(0, 5).map((d, i) => (
                <div key={i} className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
                  <div className="flex justify-between font-medium">
                    <span>{d.review_a_ext} ↔ {d.review_b_ext}</span>
                    <span className="text-violet-400">{(d.similarity_score * 100).toFixed(0)}% ({d.method})</span>
                  </div>
                  <p className="text-slate-500 truncate mt-0.5">{d.excerpt}</p>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="sa-card p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Users className="h-4 w-4 text-blue-500" />
            Reviewer Activity Signals ({signalsQuery.data?.suspicious_reviewers.length || 0})
          </div>
          <div className="space-y-2 max-h-44 overflow-y-auto text-xs">
            {signalsQuery.data?.reviewer_signals_available === false ? (
              <p className="text-slate-500">
                Unavailable: current dataset has no <code>reviewer_id</code> or timestamp columns.
              </p>
            ) : (signalsQuery.data?.suspicious_reviewers || []).length === 0 ? (
              <p className="text-slate-500">No elevated reviewer activity signals observed.</p>
            ) : (
              (signalsQuery.data?.suspicious_reviewers || []).map((rv) => (
                <div key={rv.id} className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
                  <div className="flex justify-between font-medium">
                    <span>{rv.external_reviewer_id}</span>
                    <span className="text-amber-500">{rv.suspicious_review_count}/{rv.total_reviews} flagged</span>
                  </div>
                  <p className="text-slate-500 mt-0.5">
                    Avg {rv.average_rating}★ · {rv.timing_pattern || 'Observed history'}
                  </p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Cases Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Create & List Cases */}
        <div className="lg:col-span-5 space-y-4">
          <form onSubmit={handleCreateCase} className="sa-card p-4 space-y-3">
            <h2 className="text-sm font-semibold flex items-center gap-1.5">
              <Plus className="h-4 w-4 text-blue-500" />
              Open New Investigation Case
            </h2>
            <input
              type="text"
              required
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="Case title (e.g., Coordinated 5-star burst on Audio)"
              className="sa-input text-xs"
            />
            <textarea
              rows={2}
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
              placeholder="Initial triage summary..."
              className="sa-input text-xs"
            />
            <div className="flex gap-2">
              <select value={newPriority} onChange={(e) => setNewPriority(e.target.value)} className="sa-input text-xs w-36">
                {['Low', 'Medium', 'High', 'Critical'].map((p) => (
                  <option key={p} value={p}>{p} Priority</option>
                ))}
              </select>
              <button type="submit" disabled={creating} className="sa-btn-primary text-xs flex-1">
                {creating ? 'Creating...' : 'Create Investigation'}
              </button>
            </div>
          </form>

          <div className="sa-card divide-y divide-slate-200 dark:divide-slate-800">
            {(invQuery.data || []).length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">No investigation cases yet.</div>
            ) : (
              invQuery.data?.map((inv) => (
                <button
                  key={inv.id}
                  type="button"
                  onClick={() => setSelectedInvId(inv.id)}
                  className={`w-full text-left p-4 transition hover:bg-slate-50 dark:hover:bg-obsidian-850 ${
                    activeCase?.id === inv.id ? 'bg-blue-500/10 border-l-2 border-blue-500' : ''
                  }`}
                >
                  <div className="flex justify-between items-center text-xs mb-1">
                    <span className="font-semibold text-blue-500">{inv.status}</span>
                    <span className="text-slate-500">{inv.priority} · {inv.review_count} review(s)</span>
                  </div>
                  <div className="text-sm font-medium">{inv.title}</div>
                  {inv.human_decision && (
                    <div className="text-[11px] text-emerald-500 mt-1">Decision: {inv.human_decision}</div>
                  )}
                </button>
              ))
            )}
          </div>
        </div>

        {/* Right: Active Case Workspace */}
        <div className="lg:col-span-7">
          {!activeCase ? (
            <div className="sa-card p-10 text-center text-sm text-slate-500">
              Select or create an investigation case to review evidence and record analyst decisions.
            </div>
          ) : (
            <div className="sa-card p-5 space-y-5">
              <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
                <div>
                  <div className="text-xs text-slate-500">Case #{activeCase.id}</div>
                  <h2 className="text-lg font-bold">{activeCase.title}</h2>
                  {activeCase.description && (
                    <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">{activeCase.description}</p>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  <select
                    value={activeCase.status}
                    onChange={(e) => handleUpdateCase(activeCase.id, { status: e.target.value })}
                    className="sa-input text-xs w-auto"
                    aria-label="Investigation status"
                  >
                    {STATUS_OPTIONS.map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                  <select
                    value={activeCase.human_decision || ''}
                    onChange={(e) => handleUpdateCase(activeCase.id, { human_decision: e.target.value })}
                    className="sa-input text-xs w-auto"
                    aria-label="Human analyst decision"
                  >
                    {HUMAN_DECISIONS.map((d) => (
                      <option key={d} value={d}>{d || 'Human Decision: Pending'}</option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Linked Reviews ({activeCase.reviews.length})
                </h3>
                {activeCase.reviews.length === 0 ? (
                  <p className="text-xs text-slate-500">No reviews attached to this case yet.</p>
                ) : (
                  <div className="space-y-2">
                    {activeCase.reviews.map((r) => (
                      <div key={r.id} className="rounded-lg border border-slate-200 dark:border-slate-800 p-3 text-xs">
                        <div className="flex justify-between font-medium mb-1">
                          <span>{r.external_review_id} · {r.product_name} ({r.reviewer_id || 'Unknown'})</span>
                          <RiskScoreBadge score={r.risk_score} />
                        </div>
                        <p className="text-slate-500 dark:text-slate-400">{r.review_text}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Analyst Investigation Notes
                </h3>
                <form onSubmit={handleAddNote} className="flex gap-2">
                  <input
                    type="text"
                    value={noteInput}
                    onChange={(e) => setNoteInput(e.target.value)}
                    placeholder="Record an observable finding or human verification note..."
                    className="sa-input text-xs flex-1"
                  />
                  <button type="submit" className="sa-btn-primary text-xs">
                    <MessageSquarePlus className="h-3.5 w-3.5" />
                    Add Note
                  </button>
                </form>
                <div className="space-y-2 max-h-48 overflow-y-auto">
                  {activeCase.notes.map((n) => (
                    <div key={n.id} className="rounded-lg bg-slate-50 dark:bg-obsidian-850 border border-slate-200 dark:border-slate-800 p-3 text-xs">
                      <div className="text-[11px] text-slate-400 mb-1">{n.created_at.slice(0, 19).replace('T', ' ')}</div>
                      <div>{n.note}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
