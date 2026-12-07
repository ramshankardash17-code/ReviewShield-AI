import React, { useState } from 'react'
import { AlertCircle, CheckCircle2, FileSearch, Info, Sparkles } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, formatApiError } from '../services/api'
import { ReviewDetail } from '../types'
import { PredictionBadge, RiskGauge, SentimentBadge } from '../components/reviews/RiskBadges'

export default function ReviewAnalysisPage() {
  const [form, setForm] = useState({
    review_text: '',
    product_id: 'PROD-AUDIO-101',
    product_name: 'AeroSound Pro ANC Headphones',
    category: 'Electronics',
    reviewer_id: 'REV-ANALYST-TEST',
    rating: 5,
    verified_purchase: false,
    save_to_db: true
  })
  const [result, setResult] = useState<ReviewDetail | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (form.review_text.trim().length < 3) {
      setError('Please enter at least 3 characters of review text.')
      return
    }
    setError('')
    setLoading(true)
    try {
      const res = await api.post<ReviewDetail>('/reviews/analyze', form)
      setResult(res.data)
    } catch (err) {
      setError(formatApiError(err))
    } finally {
      setLoading(false)
    }
  }

  const limeTokens = result?.explanation_details?.lime_tokens || []
  const contribData = (result?.explanation_details?.feature_contributions || []).map((f) => ({
    feature: f.feature,
    contribution: f.contribution
  }))

  const highlightReviewText = (text: string) => {
    if (!limeTokens.length) return text
    const tokenMap = new Map(limeTokens.map((t) => [t.token.toLowerCase(), t]))
    return text.split(/(\b\w+\b)/).map((part, idx) => {
      const hit = tokenMap.get(part.toLowerCase())
      if (!hit) return <React.Fragment key={idx}>{part}</React.Fragment>
      const cls =
        hit.weight > 0
          ? 'bg-rose-500/25 text-rose-300 px-1 rounded'
          : 'bg-emerald-500/25 text-emerald-300 px-1 rounded'
      return (
        <span key={idx} className={cls} title={`LIME weight: ${hit.weight}`}>
          {part}
        </span>
      )
    })
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Individual Review Analysis</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
          Score a review with the trained ML classifier, VADER sentiment, similarity lookup, and LIME explainability.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Input Form */}
        <form onSubmit={handleSubmit} className="sa-card p-5 lg:col-span-5 space-y-4 h-fit">
          <h2 className="text-base font-semibold flex items-center gap-2">
            <FileSearch className="h-4 w-4 text-blue-500" />
            Review Submission
          </h2>

          {error && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-400 flex items-start gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Review Text *</label>
            <textarea
              rows={5}
              required
              value={form.review_text}
              onChange={(e) => setForm({ ...form, review_text: e.target.value })}
              placeholder="Paste or type a product review to evaluate..."
              className="sa-input"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-400 mb-1">Product ID *</label>
              <input
                type="text"
                required
                value={form.product_id}
                onChange={(e) => setForm({ ...form, product_id: e.target.value })}
                className="sa-input"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-400 mb-1">Product Name</label>
              <input
                type="text"
                value={form.product_name}
                onChange={(e) => setForm({ ...form, product_name: e.target.value })}
                className="sa-input"
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-400 mb-1">Category</label>
              <input
                type="text"
                value={form.category}
                onChange={(e) => setForm({ ...form, category: e.target.value })}
                className="sa-input"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-400 mb-1">Reviewer ID</label>
              <input
                type="text"
                value={form.reviewer_id}
                onChange={(e) => setForm({ ...form, reviewer_id: e.target.value })}
                className="sa-input"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-400 mb-1">Rating (1-5)</label>
              <select
                value={form.rating}
                onChange={(e) => setForm({ ...form, rating: Number(e.target.value) })}
                className="sa-input"
              >
                {[5, 4, 3, 2, 1].map((n) => (
                  <option key={n} value={n}>{n} ★</option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex items-center justify-between text-xs pt-1">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={form.verified_purchase}
                onChange={(e) => setForm({ ...form, verified_purchase: e.target.checked })}
                className="rounded border-slate-600"
              />
              <span>Verified Purchase</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={form.save_to_db}
                onChange={(e) => setForm({ ...form, save_to_db: e.target.checked })}
                className="rounded border-slate-600"
              />
              <span>Save to PostgreSQL</span>
            </label>
          </div>

          <div className="flex gap-2 pt-2">
            <button type="submit" disabled={loading} className="sa-btn-primary flex-1">
              <Sparkles className="h-4 w-4" />
              {loading ? 'Analysing...' : 'Run ML Analysis'}
            </button>
            <button
              type="button"
              onClick={() =>
                setForm({
                  ...form,
                  review_text: 'OMG AMAZING BEST PRODUCT EVER!!! 100% LIFE CHANGING MUST BUY RIGHT NOW FOR EVERYONE!!!',
                  rating: 5,
                  verified_purchase: false
                })
              }
              className="sa-btn-secondary text-xs"
            >
              Load Sample
            </button>
          </div>
        </form>

        {/* Results Panel */}
        <div className="lg:col-span-7 space-y-5">
          {!result ? (
            <div className="sa-card p-10 text-center space-y-2 text-slate-500 dark:text-slate-400">
              <Sparkles className="h-8 w-8 mx-auto text-violet-500 opacity-75" />
              <div className="font-medium text-slate-700 dark:text-slate-200">Ready for Analysis</div>
              <p className="text-xs max-w-md mx-auto">
                Submit a review to view its calibrated suspicion probability, 0-100 risk gauge, sentiment score, LIME highlights, and investigation guidance.
              </p>
            </div>
          ) : (
            <>
              {/* Score & Gauge Summary */}
              <div className="sa-card p-5 grid grid-cols-1 sm:grid-cols-3 gap-4 items-center">
                <RiskGauge score={result.risk_score} />
                <div className="sm:col-span-2 space-y-3">
                  <div className="flex items-center gap-2 flex-wrap">
                    <PredictionBadge prediction={result.prediction} />
                    <SentimentBadge sentiment={result.sentiment} />
                    {result.confidence_level && (
                      <span className="text-xs px-2.5 py-0.5 rounded-full border border-slate-300 dark:border-slate-700">
                        Confidence: <strong>{result.confidence_level}</strong>
                      </span>
                    )}
                  </div>

                  {/* Probability Bar */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-500 dark:text-slate-400">Model Suspicion Probability</span>
                      <span className="font-semibold">
                        {result.model_probability !== null && result.model_probability !== undefined
                          ? `${(result.model_probability * 100).toFixed(1)}%`
                          : 'N/A'}
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-200 dark:bg-obsidian-800 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-blue-500 to-violet-500"
                        style={{ width: `${Math.min(100, (result.model_probability || 0) * 100)}%` }}
                      />
                    </div>
                  </div>

                  <p className="text-xs text-slate-500 dark:text-slate-400 flex items-start gap-1.5">
                    <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-blue-500" />
                    <span>
                      Thresholds: 0-29 Low, 30-59 Moderate, 60-79 High, 80-100 Very High. Never treat a score as proof of fraud.
                    </span>
                  </p>
                </div>
              </div>

              {/* Highlighted Text & Explanation */}
              <div className="sa-card p-5 space-y-3">
                <h3 className="text-sm font-semibold">Highlighted Review Text (LIME Token Attributions)</h3>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-obsidian-850 p-3.5 text-sm leading-relaxed">
                  {highlightReviewText(result.review_text)}
                </div>
                <p className="text-sm text-slate-700 dark:text-slate-300">{result.explanation_summary}</p>
              </div>

              {/* Feature Contributions Chart */}
              {contribData.length > 0 && (
                <div className="sa-card p-5">
                  <h3 className="text-sm font-semibold mb-1">Top Model Feature Contributions</h3>
                  <p className="text-xs text-slate-500 mb-3">Positive weights increase suspicion; negative weights support genuine classification.</p>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={contribData} layout="vertical" margin={{ left: 40 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                        <XAxis type="number" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                        <YAxis dataKey="feature" type="category" width={110} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                        <Bar dataKey="contribution">
                          {contribData.map((entry, idx) => (
                            <Cell key={idx} fill={entry.contribution >= 0 ? '#F43F5E' : '#10B981'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Next Steps & Limitations */}
              <div className="sa-card p-5 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div>
                  <h4 className="font-semibold text-sm mb-2 flex items-center gap-1.5">
                    <CheckCircle2 className="h-4 w-4 text-blue-500" />
                    Recommended Next Steps
                  </h4>
                  <ul className="space-y-1.5 text-slate-600 dark:text-slate-300 list-disc pl-4">
                    {(result.explanation_details?.recommended_next_steps || []).map((step, i) => (
                      <li key={i}>{step}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <h4 className="font-semibold text-sm mb-2">What the Model Cannot Determine</h4>
                  <p className="text-slate-500 dark:text-slate-400 leading-relaxed">
                    {result.explanation_details?.what_model_cannot_determine}
                  </p>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
