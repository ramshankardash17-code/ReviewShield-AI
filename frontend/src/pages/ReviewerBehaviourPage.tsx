import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Info, Users } from 'lucide-react'
import { api } from '../services/api'
import { ReviewerSummary } from '../types'
import { PredictionBadge, RiskScoreBadge } from '../components/reviews/RiskBadges'

interface ReviewerListResponse {
  available: boolean
  reason?: string | null
  required_columns: string[]
  items: ReviewerSummary[]
}

interface ReviewerDetail extends ReviewerSummary {
  reviews: {
    id: number
    external_review_id: string
    rating: number
    sentiment: string
    prediction: string
    risk_score: number
    review_date?: string | null
    review_text: string
  }[]
}

export default function ReviewerBehaviourPage() {
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const listQuery = useQuery<ReviewerListResponse>({
    queryKey: ['reviewers'],
    queryFn: async () => (await api.get('/reviewers')).data
  })

  const items = listQuery.data?.items || []
  const activeId = selectedId || items[0]?.external_reviewer_id || null

  const detailQuery = useQuery<ReviewerDetail>({
    queryKey: ['reviewer-detail', activeId],
    queryFn: async () => (await api.get(`/reviewers/${activeId}`)).data,
    enabled: Boolean(listQuery.data?.available && activeId)
  })

  if (listQuery.data && !listQuery.data.available) {
    return (
      <div className="space-y-6 max-w-3xl">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Reviewer Behaviour Analysis</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Observable reviewer-level activity analytics.
          </p>
        </div>
        <div className="sa-card p-8 space-y-4">
          <div className="flex items-start gap-3">
            <Info className="h-6 w-6 text-blue-500 shrink-0 mt-0.5" />
            <div className="space-y-2">
              <h2 className="text-base font-semibold">Unavailable for Current Dataset</h2>
              <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                {listQuery.data.reason}
              </p>
              <div className="pt-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                  Required Columns to Enable Reviewer Behaviour Analytics
                </div>
                <div className="flex flex-wrap gap-2">
                  {listQuery.data.required_columns.map((col) => (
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

  const detail = detailQuery.data
  const bf = detail?.behaviour_features || {}

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Reviewer Behaviour Analysis</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Observable activity profiles (frequency, rating deviation, duplicates, and product diversity).
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 sa-card divide-y divide-slate-200 dark:divide-slate-800 max-h-[640px] overflow-y-auto">
          {items.map((rv) => (
            <button
              key={rv.id}
              type="button"
              onClick={() => setSelectedId(rv.external_reviewer_id)}
              className={`w-full text-left p-4 transition hover:bg-slate-50 dark:hover:bg-obsidian-850 ${
                activeId === rv.external_reviewer_id ? 'bg-blue-500/10 border-l-2 border-blue-500' : ''
              }`}
            >
              <div className="flex justify-between items-center text-xs mb-1">
                <span className="font-mono font-semibold">{rv.external_reviewer_id}</span>
                <span className={rv.suspicious_review_count > 0 ? 'text-rose-400 font-medium' : 'text-emerald-400'}>
                  {rv.suspicious_review_count}/{rv.total_reviews} flagged
                </span>
              </div>
              <div className="text-xs text-slate-500 flex justify-between">
                <span>Avg {rv.average_rating}★ · {rv.average_review_length} words</span>
                <span>{rv.risk_profile}</span>
              </div>
            </button>
          ))}
        </div>

        <div className="lg:col-span-7">
          {!detail ? (
            <div className="sa-card p-8 text-center text-sm text-slate-500">Select a reviewer to inspect behavioural metrics.</div>
          ) : (
            <div className="sa-card p-5 space-y-5">
              <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-4">
                <div className="flex items-center gap-3">
                  <div className="h-10 w-10 rounded-lg bg-violet-500/15 text-violet-400 flex items-center justify-center">
                    <Users className="h-5 w-5" />
                  </div>
                  <div>
                    <h2 className="text-lg font-bold font-mono">{detail.external_reviewer_id}</h2>
                    <div className="text-xs text-slate-500">{detail.risk_profile}</div>
                  </div>
                </div>
                <span className="text-xs px-2.5 py-1 rounded bg-slate-100 dark:bg-obsidian-850">
                  {bf.history_available ? 'Multi-Review History' : 'Single Review Observed'}
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <Stat label="Total Reviews" value={detail.total_reviews} />
                <Stat label="Avg Rating" value={`${detail.average_rating} ★`} />
                <Stat label="Rating Std Dev" value={bf.rating_deviation ?? '—'} />
                <Stat label="Extreme Ratings" value={`${bf.extreme_rating_pct ?? 0}%`} />
                <Stat label="Freq / Day" value={bf.review_frequency_per_day ?? 'N/A'} />
                <Stat label="Duplicate Count" value={bf.duplicate_review_count ?? 0} />
                <Stat label="Avg Word Length" value={detail.average_review_length} />
                <Stat label="Product Diversity" value={bf.product_diversity ?? 1} />
              </div>

              <div className="rounded-lg bg-slate-50 dark:bg-obsidian-850 border border-slate-200 dark:border-slate-800 p-3 text-xs">
                <span className="font-semibold">Observed Timing Pattern:</span> {bf.timing_pattern || 'Single review'}
              </div>

              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Observed Reviews by Reviewer
                </h3>
                <div className="space-y-2 max-h-72 overflow-y-auto">
                  {detail.reviews.map((r) => (
                    <div key={r.id} className="rounded-lg border border-slate-200 dark:border-slate-800 p-3 text-xs space-y-1">
                      <div className="flex justify-between items-center gap-2">
                        <span className="font-mono font-medium">
                          {r.external_review_id} · {r.rating}★ · {r.review_date ? r.review_date.slice(0, 10) : 'No timestamp'}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <PredictionBadge prediction={r.prediction} />
                          <RiskScoreBadge score={r.risk_score} />
                        </div>
                      </div>
                      <p className="text-slate-500 dark:text-slate-400">{r.review_text}</p>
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

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
      <div className="text-slate-500">{label}</div>
      <div className="text-base font-bold mt-0.5">{value}</div>
    </div>
  )
}
