import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, CheckCircle2, Copy, ShieldAlert, X } from 'lucide-react'
import { api } from '../../services/api'
import { ReviewDetail } from '../../types'
import { PredictionBadge, RiskScoreBadge, SentimentBadge } from './RiskBadges'

interface Props {
  reviewId: number | null
  onClose: () => void
  onInvestigationCreated?: () => void
}

export default function ReviewDetailDrawer({ reviewId, onClose, onInvestigationCreated }: Props) {
  const [creatingInv, setCreatingInv] = useState(false)
  const [invMsg, setInvMsg] = useState('')

  const { data: detail, isLoading } = useQuery<ReviewDetail>({
    queryKey: ['review-detail', reviewId],
    queryFn: async () => (await api.get(`/reviews/${reviewId}`)).data,
    enabled: reviewId !== null
  })

  if (reviewId === null) return null

  const handleOpenInvestigation = async () => {
    if (!detail) return
    setCreatingInv(true)
    setInvMsg('')
    try {
      await api.post('/investigations', {
        title: `Review Investigation: ${detail.external_review_id}`,
        description: `Opened from Review Explorer for ${detail.product_name} (Risk score ${detail.risk_score}/100).`,
        priority: detail.risk_score >= 80 ? 'Critical' : detail.risk_score >= 60 ? 'High' : 'Medium',
        review_ids: [detail.id],
        initial_note: detail.explanation_summary || 'Queued for human verification.'
      })
      setInvMsg('Investigation case created.')
      onInvestigationCreated?.()
    } catch {
      setInvMsg('Failed to create investigation case.')
    } finally {
      setCreatingInv(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/60 flex justify-end">
      <div className="w-full max-w-2xl bg-white dark:bg-obsidian-900 border-l border-slate-200 dark:border-slate-800 h-full overflow-y-auto p-6 space-y-6">
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              {detail && <PredictionBadge prediction={detail.prediction} />}
              {detail && <RiskScoreBadge score={detail.risk_score} />}
              {detail && <SentimentBadge sentiment={detail.sentiment} />}
              {detail?.is_sample && (
                <span className="text-[11px] px-2 py-0.5 rounded bg-violet-500/15 text-violet-400 border border-violet-500/30">
                  Demo Sample
                </span>
              )}
            </div>
            <h2 className="text-lg font-semibold mt-2">
              {detail?.external_review_id || `Review #${reviewId}`}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {detail?.product_name} ({detail?.category}) · Reviewer: {detail?.reviewer_id || 'Unspecified'} · Rating: {detail?.rating}/5
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-100 dark:hover:bg-obsidian-800"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {isLoading || !detail ? (
          <div className="text-sm text-slate-500 py-8 text-center">Loading review intelligence...</div>
        ) : (
          <>
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-obsidian-850 p-4 text-sm leading-relaxed">
              {detail.review_text}
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <StatBox label="Model Probability" value={detail.model_probability !== null && detail.model_probability !== undefined ? `${(detail.model_probability * 100).toFixed(1)}%` : 'N/A'} />
              <StatBox label="Sentiment Score" value={`${detail.sentiment_score?.toFixed(3) ?? '0.000'}`} />
              <StatBox label="Verified Purchase" value={detail.verified_purchase ? 'Yes' : 'No'} />
              <StatBox label="Model Version" value={detail.model_version || '—'} />
            </div>

            <div className="space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Explanation Summary
              </h3>
              <p className="text-sm text-slate-700 dark:text-slate-300">{detail.explanation_summary}</p>
            </div>

            {/* Risk Factors */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="rounded-lg border border-rose-500/20 bg-rose-500/5 p-3.5 space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-500">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  Factors Increasing Risk
                </div>
                {(detail.explanation_details?.risk_increasing_factors || []).length === 0 ? (
                  <p className="text-xs text-slate-500">No risk-increasing signals flagged.</p>
                ) : (
                  <ul className="space-y-1.5 text-xs">
                    {detail.explanation_details?.risk_increasing_factors?.map((f, idx) => (
                      <li key={idx}>
                        <span className="font-medium text-slate-800 dark:text-slate-200">{f.factor}:</span>{' '}
                        <span className="text-slate-600 dark:text-slate-400">{f.detail}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3.5 space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-500">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Factors Reducing Risk
                </div>
                {(detail.explanation_details?.risk_decreasing_factors || []).length === 0 ? (
                  <p className="text-xs text-slate-500">No risk-mitigating factors recorded.</p>
                ) : (
                  <ul className="space-y-1.5 text-xs">
                    {detail.explanation_details?.risk_decreasing_factors?.map((f, idx) => (
                      <li key={idx}>
                        <span className="font-medium text-slate-800 dark:text-slate-200">{f.factor}:</span>{' '}
                        <span className="text-slate-600 dark:text-slate-400">{f.detail}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>

            {/* Similarity Matches */}
            {(detail.similarity_matches || []).length > 0 && (
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                  <Copy className="h-3.5 w-3.5" />
                  Detected Similar / Duplicate Reviews
                </h3>
                <div className="space-y-2">
                  {detail.similarity_matches?.map((m, idx) => (
                    <div key={idx} className="rounded-lg border border-slate-200 dark:border-slate-800 p-3 text-xs">
                      <div className="flex justify-between font-medium mb-1">
                        <span>{m.external_review_id || `Review #${m.similar_review_id}`}</span>
                        <span className="text-violet-400">
                          {m.method} · {(m.similarity_score * 100).toFixed(1)}% match
                        </span>
                      </div>
                      <p className="text-slate-500 dark:text-slate-400">{m.excerpt}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Open Investigation Action */}
            <div className="border-t border-slate-200 dark:border-slate-800 pt-4 flex items-center justify-between gap-3">
              <span className="text-xs text-slate-500">
                {invMsg || 'Model outputs require human verification before any moderation action.'}
              </span>
              <button
                type="button"
                disabled={creatingInv}
                onClick={handleOpenInvestigation}
                className="sa-btn-primary text-xs shrink-0"
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                {creatingInv ? 'Creating...' : 'Open Investigation Case'}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

function StatBox({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
      <div className="text-slate-500 dark:text-slate-400">{label}</div>
      <div className="font-semibold mt-0.5 truncate">{value}</div>
    </div>
  )
}
