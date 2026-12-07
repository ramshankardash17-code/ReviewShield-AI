import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowUpDown, Download, Eye, Search } from 'lucide-react'
import { api, API_BASE_URL } from '../services/api'
import { ReviewRow } from '../types'
import { PredictionBadge, RiskScoreBadge, SentimentBadge } from '../components/reviews/RiskBadges'
import ReviewDetailDrawer from '../components/reviews/ReviewDetailDrawer'

interface ExplorerResponse {
  total: number
  page: number
  page_size: number
  total_pages: number
  items: ReviewRow[]
}

export default function ReviewExplorerPage() {
  const [search, setSearch] = useState('')
  const [prediction, setPrediction] = useState('')
  const [sentiment, setSentiment] = useState('')
  const [riskMin, setRiskMin] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [sortBy, setSortBy] = useState('review_date')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(1)
  const [selectedReviewId, setSelectedReviewId] = useState<number | null>(null)

  const queryParams: Record<string, string | number> = {
    page,
    page_size: 12,
    sort_by: sortBy,
    sort_dir: sortDir
  }
  if (search) queryParams.search = search
  if (prediction) queryParams.prediction = prediction
  if (sentiment) queryParams.sentiment = sentiment
  if (riskMin) queryParams.risk_min = Number(riskMin)
  if (dateFrom) queryParams.date_from = dateFrom
  if (dateTo) queryParams.date_to = dateTo

  const { data, isLoading, refetch } = useQuery<ExplorerResponse>({
    queryKey: ['reviews-explorer', queryParams],
    queryFn: async () => (await api.get('/reviews', { params: queryParams })).data
  })

  const toggleSort = (col: string) => {
    if (sortBy === col) setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    else {
      setSortBy(col)
      setSortDir('desc')
    }
  }

  const exportUrl = (() => {
    const p = new URLSearchParams()
    if (search) p.set('search', search)
    if (prediction) p.set('prediction', prediction)
    if (sentiment) p.set('sentiment', sentiment)
    if (riskMin) p.set('risk_min', riskMin)
    if (dateFrom) p.set('date_from', dateFrom)
    if (dateTo) p.set('date_to', dateTo)
    return `${API_BASE_URL}/reviews/export?${p.toString()}`
  })()

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Review Explorer</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Search, filter, inspect LIME explanations, and export scored reviews.
          </p>
        </div>
        <a href={exportUrl} className="sa-btn-secondary text-xs w-fit">
          <Download className="h-3.5 w-3.5" />
          Export Filtered CSV
        </a>
      </div>

      {/* Filters */}
      <div className="sa-card p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
        <div className="relative lg:col-span-2">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value)
              setPage(1)
            }}
            placeholder="Search review text or ID..."
            className="sa-input pl-9 text-xs"
          />
        </div>
        <select
          value={prediction}
          onChange={(e) => {
            setPrediction(e.target.value)
            setPage(1)
          }}
          className="sa-input text-xs"
        >
          <option value="">All Predictions</option>
          <option value="Suspicious">Suspicious</option>
          <option value="Likely Genuine">Likely Genuine</option>
        </select>
        <select
          value={sentiment}
          onChange={(e) => {
            setSentiment(e.target.value)
            setPage(1)
          }}
          className="sa-input text-xs"
        >
          <option value="">All Sentiments</option>
          <option value="Positive">Positive</option>
          <option value="Neutral">Neutral</option>
          <option value="Negative">Negative</option>
        </select>
        <select
          value={riskMin}
          onChange={(e) => {
            setRiskMin(e.target.value)
            setPage(1)
          }}
          className="sa-input text-xs"
        >
          <option value="">Min Risk: Any</option>
          <option value="30">Risk ≥ 30 (Moderate+)</option>
          <option value="60">Risk ≥ 60 (High+)</option>
          <option value="80">Risk ≥ 80 (Very High)</option>
        </select>
        <div className="flex gap-1.5">
          <input
            type="date"
            value={dateFrom}
            onChange={(e) => {
              setDateFrom(e.target.value)
              setPage(1)
            }}
            className="sa-input text-xs px-2"
            title="From date"
          />
          <input
            type="date"
            value={dateTo}
            onChange={(e) => {
              setDateTo(e.target.value)
              setPage(1)
            }}
            className="sa-input text-xs px-2"
            title="To date"
          />
        </div>
      </div>

      {/* Table */}
      <div className="sa-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 dark:bg-obsidian-850 text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="px-4 py-3">Review ID</th>
                <th className="px-4 py-3">Reviewer</th>
                <th className="px-4 py-3">Product</th>
                <th className="px-4 py-3 cursor-pointer" onClick={() => toggleSort('rating')}>
                  <span className="inline-flex items-center gap-1">Rating <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-4 py-3">Sentiment</th>
                <th className="px-4 py-3 cursor-pointer" onClick={() => toggleSort('risk_score')}>
                  <span className="inline-flex items-center gap-1">Risk <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-4 py-3">Prediction</th>
                <th className="px-4 py-3 cursor-pointer" onClick={() => toggleSort('review_date')}>
                  <span className="inline-flex items-center gap-1">Date <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80 text-xs">
              {isLoading ? (
                <tr><td colSpan={10} className="px-4 py-8 text-center text-slate-500">Loading reviews...</td></tr>
              ) : (data?.items || []).length === 0 ? (
                <tr><td colSpan={10} className="px-4 py-8 text-center text-slate-500">No reviews match filters.</td></tr>
              ) : (
                data?.items.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-obsidian-850/60">
                    <td className="px-4 py-3 font-mono font-medium whitespace-nowrap">{r.external_review_id}</td>
                    <td className="px-4 py-3 whitespace-nowrap text-slate-500 dark:text-slate-400">{r.reviewer_id || '—'}</td>
                    <td className="px-4 py-3 max-w-[160px] truncate">{r.product_name}</td>
                    <td className="px-4 py-3 whitespace-nowrap">{r.rating.toFixed(1)} ★</td>
                    <td className="px-4 py-3 whitespace-nowrap"><SentimentBadge sentiment={r.sentiment} /></td>
                    <td className="px-4 py-3 whitespace-nowrap"><RiskScoreBadge score={r.risk_score} /></td>
                    <td className="px-4 py-3 whitespace-nowrap"><PredictionBadge prediction={r.prediction} /></td>
                    <td className="px-4 py-3 whitespace-nowrap text-slate-500">{r.review_date.slice(0, 10)}</td>
                    <td className="px-4 py-3 whitespace-nowrap">{r.investigation_status || 'Unassigned'}</td>
                    <td className="px-4 py-3 text-right whitespace-nowrap">
                      <button type="button" onClick={() => setSelectedReviewId(r.id)} className="sa-btn-secondary py-1 px-2 text-xs">
                        <Eye className="h-3.5 w-3.5" />
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {data && (
          <div className="px-4 py-3 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between text-xs text-slate-500">
            <span>
              Showing {data.items.length} of {data.total} reviews (Page {data.page} of {data.total_pages})
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="sa-btn-secondary py-1 px-3 text-xs"
              >
                Previous
              </button>
              <button
                type="button"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => p + 1)}
                className="sa-btn-secondary py-1 px-3 text-xs"
              >
                Next
              </button>
            </div>
          </div>
        )}
      </div>

      <ReviewDetailDrawer
        reviewId={selectedReviewId}
        onClose={() => setSelectedReviewId(null)}
        onInvestigationCreated={() => refetch()}
      />
    </div>
  )
}
