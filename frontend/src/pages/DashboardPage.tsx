import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Copy,
  Eye,
  FileSearch,
  Info,
  RefreshCw,
  ShieldAlert,
  TrendingUp
} from 'lucide-react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from 'recharts'
import { Link } from 'react-router-dom'
import { api, formatApiError } from '../services/api'
import { DashboardSummary, TrendsResponse } from '../types'
import { PredictionBadge, RiskScoreBadge, SentimentBadge } from '../components/reviews/RiskBadges'
import ReviewDetailDrawer from '../components/reviews/ReviewDetailDrawer'

const CLASS_COLORS = ['#10B981', '#F43F5E']
const ORIG_COLORS = ['#8B5CF6', '#3B82F6']
const SENTIMENT_COLORS: Record<string, string> = {
  Positive: '#3B82F6',
  Neutral: '#64748B',
  Negative: '#8B5CF6'
}
const RISK_BUCKET_COLORS = ['#10B981', '#F59E0B', '#F97316', '#F43F5E']

export default function DashboardPage() {
  const [datasetId, setDatasetId] = useState<string>('')
  const [category, setCategory] = useState('')
  const [riskBand, setRiskBand] = useState('')
  const [selectedReviewId, setSelectedReviewId] = useState<number | null>(null)

  const params: Record<string, string | number> = {}
  if (datasetId) params.dataset_id = Number(datasetId)
  if (category) params.category = category
  if (riskBand) params.risk_band = riskBand

  const summaryQuery = useQuery<DashboardSummary>({
    queryKey: ['dashboard-summary', params],
    queryFn: async () => (await api.get('/dashboard/summary', { params })).data
  })

  const trendsQuery = useQuery<TrendsResponse>({
    queryKey: ['dashboard-trends', params],
    queryFn: async () => (await api.get('/dashboard/trends', { params })).data
  })

  const refetchAll = () => {
    summaryQuery.refetch()
    trendsQuery.refetch()
  }

  if (summaryQuery.isLoading) {
    return (
      <div className="space-y-6">
        <div className="sa-card p-6 flex items-center gap-3 text-sm text-slate-500 dark:text-slate-300">
          <RefreshCw className="h-4 w-4 animate-spin text-blue-500" />
          <span>Loading live PostgreSQL dataset analytics...</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-4">
          {[...Array(6)].map((_, i) => (
            <div key={i} className="sa-card h-24 animate-pulse bg-slate-100 dark:bg-obsidian-900" />
          ))}
        </div>
      </div>
    )
  }

  if (summaryQuery.isError) {
    return (
      <div className="sa-card p-8 text-center space-y-3">
        <AlertTriangle className="h-8 w-8 text-amber-500 mx-auto" />
        <h2 className="text-base font-semibold">Unable to reach backend analytics API</h2>
        <p className="text-sm text-slate-500 dark:text-slate-400 max-w-md mx-auto">
          {formatApiError(summaryQuery.error)}
        </p>
        <button type="button" onClick={refetchAll} className="sa-btn-primary">
          <RefreshCw className="h-4 w-4" />
          Retry Connection
        </button>
      </div>
    )
  }

  const summary = summaryQuery.data!
  const trends = trendsQuery.data
  const kpis = summary.kpis
  const activeDs = summary.active_dataset
  const modelPerf = summary.model_performance
  const cm = modelPerf?.metrics?.confusion_matrix

  return (
    <div className="space-y-6">
      {/* Header + Filters */}
      <div className="flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Fraud & Review Intelligence Dashboard</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
            Live SQL aggregations computed from {activeDs ? `${activeDs.name} (${activeDs.total_records.toLocaleString()} records)` : 'PostgreSQL'}.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={datasetId || (activeDs?.id?.toString() ?? '')}
            onChange={(e) => {
              setDatasetId(e.target.value)
              setCategory('')
            }}
            className="sa-input w-auto text-xs py-1.5"
            aria-label="Select dataset"
          >
            {summary.datasets.map((ds) => (
              <option key={ds.id} value={ds.id}>
                {ds.name} ({ds.total_records.toLocaleString()} rows)
              </option>
            ))}
          </select>

          <select
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="sa-input w-auto text-xs py-1.5"
            aria-label="Filter by category"
          >
            <option value="">All Categories</option>
            {summary.available_categories.map((cat) => (
              <option key={cat} value={cat}>{cat}</option>
            ))}
          </select>

          <select
            value={riskBand}
            onChange={(e) => setRiskBand(e.target.value)}
            className="sa-input w-auto text-xs py-1.5"
            aria-label="Filter by risk level"
          >
            <option value="">All Risk Bands</option>
            <option value="low">Low (0-29)</option>
            <option value="moderate">Moderate (30-59)</option>
            <option value="high">High (60-79)</option>
            <option value="very_high">Very High (80-100)</option>
          </select>

          <button type="button" onClick={refetchAll} className="sa-btn-secondary text-xs py-1.5">
            <RefreshCw className={`h-3.5 w-3.5 ${summaryQuery.isFetching ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Dataset Limitations Notice (Honest capability reporting) */}
      {activeDs && (!activeDs.has_reviewer_ids || !activeDs.has_product_ids || !activeDs.has_timestamps) && (
        <div className="flex items-start gap-3 rounded-xl border border-blue-500/30 bg-blue-500/10 px-4 py-3 text-xs">
          <Info className="h-4 w-4 text-blue-400 shrink-0 mt-0.5" />
          <div className="text-slate-700 dark:text-slate-200 leading-relaxed">
            <span className="font-semibold">Dataset Schema Scope ({activeDs.source_filename}):</span>{' '}
            This dataset contains <code>category</code>, <code>rating</code>, <code>label</code> (<code>CG</code>/<code>OR</code>), and <code>text_</code>.
            Because it does not contain{' '}
            {[!activeDs.has_reviewer_ids && 'reviewer_id', !activeDs.has_product_ids && 'product_id', !activeDs.has_timestamps && 'review_date']
              .filter(Boolean)
              .join(', ')}
            , reviewer behaviour, network graphs, and date-based trends are intentionally marked unavailable rather than fabricated.
          </div>
        </div>
      )}

      {kpis.total_reviews === 0 ? (
        <div className="sa-card p-10 text-center space-y-3">
          <FileSearch className="h-9 w-9 text-slate-400 mx-auto" />
          <h3 className="text-base font-semibold">No reviews match the current filters</h3>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Clear active filters or upload a CSV dataset to populate analytics.
          </p>
        </div>
      ) : (
        <>
          {/* KPI Row */}
          <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4">
            <KpiCard label="Total Reviews" value={kpis.total_reviews.toLocaleString()} icon={Activity} tone="blue" />
            <KpiCard label="Predicted Genuine" value={kpis.likely_genuine_reviews.toLocaleString()} icon={CheckCircle2} tone="emerald" />
            <KpiCard label="Predicted Suspicious" value={kpis.suspicious_reviews.toLocaleString()} icon={AlertTriangle} tone="rose" />
            <KpiCard label="Suspicious %" value={`${kpis.detection_rate.toFixed(1)}%`} icon={ShieldAlert} tone="amber" />
            <KpiCard label="Avg Risk Score" value={`${kpis.average_risk_score.toFixed(1)}`} icon={TrendingUp} tone="violet" />
            <KpiCard label="Duplicates Flagged" value={kpis.duplicate_reviews.toLocaleString()} icon={Copy} tone="blue" />
          </div>

          {/* Charts Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* 1. Original Label Distribution (CG vs OR) */}
            {summary.original_label_distribution.length > 0 ? (
              <ChartCard
                title="1. Original Label Distribution (CG vs OR)"
                subtitle="Ground-truth labels preserved from source dataset (CG = Computer-Generated, OR = Original)"
              >
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={summary.original_label_distribution}
                      dataKey="count"
                      nameKey="label"
                      cx="50%"
                      cy="46%"
                      innerRadius={55}
                      outerRadius={88}
                      paddingAngle={4}
                    >
                      {summary.original_label_distribution.map((entry, idx) => (
                        <Cell key={entry.raw_label} fill={ORIG_COLORS[idx % ORIG_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </ChartCard>
            ) : (
              <ChartCard title="1. Predicted Class Distribution" subtitle="Likely Genuine vs. Suspicious predictions">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={summary.class_distribution} dataKey="value" nameKey="name" cx="50%" cy="46%" innerRadius={55} outerRadius={88} paddingAngle={4}>
                      {summary.class_distribution.map((entry, idx) => (
                        <Cell key={entry.name} fill={CLASS_COLORS[idx % CLASS_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </ChartCard>
            )}

            {/* 2. Ratings Distribution */}
            <ChartCard title="2. Ratings Distribution (1★ to 5★)" subtitle="Actual star-rating breakdown across dataset">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.rating_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="rating" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Bar dataKey="count" name="Reviews" fill="#3B82F6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 3. Category Distribution */}
            <ChartCard title="3. Category Distribution" subtitle="Predicted Likely Genuine vs. Suspicious by product_category">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.category_analysis}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="category" tick={{ fontSize: 10, fill: '#94A3B8' }} angle={-15} textAnchor="end" height={55} />
                  <YAxis tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Legend />
                  <Bar dataKey="genuine" name="Likely Genuine" stackId="a" fill="#10B981" />
                  <Bar dataKey="suspicious" name="Suspicious" stackId="a" fill="#F43F5E" />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 4. Sentiment Distribution */}
            <ChartCard title="4. Sentiment Distribution (VADER)" subtitle="Sentiment polarity independent of fraud classification">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.sentiment_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="sentiment" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Bar dataKey="count" name="Reviews" radius={[6, 6, 0, 0]}>
                    {summary.sentiment_distribution.map((entry) => (
                      <Cell key={entry.sentiment} fill={SENTIMENT_COLORS[entry.sentiment] || '#64748B'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 5. Risk Score Distribution */}
            <ChartCard title="5. Risk Score Distribution" subtitle="0-29 Low, 30-59 Moderate, 60-79 High, 80-100 Very High">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.risk_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Bar dataKey="count" name="Reviews" radius={[6, 6, 0, 0]}>
                    {summary.risk_distribution.map((entry, idx) => (
                      <Cell key={entry.bucket} fill={RISK_BUCKET_COLORS[idx % RISK_BUCKET_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 6. Time-Series Trends OR Honest Unavailable Panel */}
            <ChartCard title="6. Review Volume Over Time" subtitle="Requires review_date timestamp column">
              {trends && trends.available ? (
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={trends.points}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                    <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                    <Legend />
                    <Area type="monotone" dataKey="genuine" name="Likely Genuine" stackId="1" stroke="#10B981" fill="#10B981" fillOpacity={0.25} />
                    <Area type="monotone" dataKey="suspicious" name="Suspicious" stackId="1" stroke="#F43F5E" fill="#F43F5E" fillOpacity={0.25} />
                  </AreaChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex flex-col items-center justify-center text-center px-6 space-y-2 border border-dashed border-slate-300 dark:border-slate-700 rounded-lg">
                  <Info className="h-6 w-6 text-slate-400" />
                  <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                    Time-Series Trends Unavailable for This Dataset
                  </div>
                  <p className="text-xs text-slate-500 dark:text-slate-400 max-w-sm">
                    {trends?.reason || 'No review_date timestamps present. Required column: review_date.'}
                  </p>
                </div>
              )}
            </ChartCard>
          </div>

          {/* Model Performance & Confusion Matrix Row */}
          {modelPerf && (
            <div className="sa-card p-5 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
              <div className="lg:col-span-7 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-base font-semibold flex items-center gap-2">
                    <BarChart3 className="h-4 w-4 text-violet-500" />
                    Active Model Performance: {modelPerf.selected_model} ({modelPerf.model_version})
                  </h2>
                  <Link to="/reports" className="text-xs text-blue-500 hover:underline">
                    Full Model Comparison →
                  </Link>
                </div>
                <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5 text-xs">
                  <MetricMini label="Accuracy" value={`${(modelPerf.metrics.accuracy * 100).toFixed(2)}%`} />
                  <MetricMini label="Precision" value={`${(modelPerf.metrics.precision * 100).toFixed(2)}%`} />
                  <MetricMini label="Recall" value={`${(modelPerf.metrics.recall * 100).toFixed(2)}%`} />
                  <MetricMini label="F1-Score" value={`${(modelPerf.metrics.f1 * 100).toFixed(2)}%`} />
                  <MetricMini label="ROC-AUC" value={modelPerf.metrics.roc_auc.toFixed(4)} />
                  <MetricMini label="CV F1" value={modelPerf.metrics.cv_f1_mean ? `${(modelPerf.metrics.cv_f1_mean * 100).toFixed(2)}%` : '—'} />
                </div>
              </div>

              {cm && (
                <div className="lg:col-span-5">
                  <div className="text-xs font-semibold text-slate-400 mb-2">
                    Holdout Confusion Matrix (Group-Aware Split)
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 text-xs text-center">
                    <div />
                    <div className="font-semibold text-slate-400">Pred: OR</div>
                    <div className="font-semibold text-slate-400">Pred: CG</div>
                    <div className="font-semibold text-slate-400 flex items-center justify-end pr-2">Actual: OR</div>
                    <div className="rounded bg-emerald-500/15 text-emerald-400 font-bold py-2">{cm[0][0].toLocaleString()}</div>
                    <div className="rounded bg-rose-500/10 text-rose-400 py-2">{cm[0][1].toLocaleString()}</div>
                    <div className="font-semibold text-slate-400 flex items-center justify-end pr-2">Actual: CG</div>
                    <div className="rounded bg-rose-500/10 text-rose-400 py-2">{cm[1][0].toLocaleString()}</div>
                    <div className="rounded bg-emerald-500/15 text-emerald-400 font-bold py-2">{cm[1][1].toLocaleString()}</div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Suspicious Review Examples */}
          <div className="sa-card overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <div>
                <h2 className="text-base font-semibold">Suspicious Review Examples</h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Original labels preserved alongside model predictions and risk scores
                </p>
              </div>
              <Link to="/reviews" className="text-xs font-medium text-blue-500 hover:underline">
                Explore All {kpis.total_reviews.toLocaleString()} Reviews →
              </Link>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 dark:bg-obsidian-850 text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
                  <tr>
                    <th className="px-4 py-2.5">Review</th>
                    <th className="px-4 py-2.5">Category</th>
                    <th className="px-4 py-2.5">Original Label</th>
                    <th className="px-4 py-2.5">Prediction</th>
                    <th className="px-4 py-2.5">Sentiment</th>
                    <th className="px-4 py-2.5">Risk</th>
                    <th className="px-4 py-2.5 text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80 text-xs">
                  {summary.recent_suspicious_reviews.map((r) => (
                    <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-obsidian-850/60">
                      <td className="px-4 py-3 max-w-xs">
                        <div className="font-medium text-slate-700 dark:text-slate-200">
                          {r.external_review_id} · {r.rating}★
                        </div>
                        <div className="text-slate-500 truncate">{r.review_text}</div>
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">{r.category}</td>
                      <td className="px-4 py-3 whitespace-nowrap font-mono">
                        {r.original_label || '—'}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap"><PredictionBadge prediction={r.prediction} /></td>
                      <td className="px-4 py-3 whitespace-nowrap"><SentimentBadge sentiment={r.sentiment} /></td>
                      <td className="px-4 py-3 whitespace-nowrap"><RiskScoreBadge score={r.risk_score} /></td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => setSelectedReviewId(r.id)}
                          className="sa-btn-secondary py-1 px-2.5 text-xs"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      <ReviewDetailDrawer
        reviewId={selectedReviewId}
        onClose={() => setSelectedReviewId(null)}
        onInvestigationCreated={() => summaryQuery.refetch()}
      />
    </div>
  )
}

function KpiCard({
  label,
  value,
  icon: Icon,
  tone
}: {
  label: string
  value: string | number
  icon: React.ComponentType<{ className?: string }>
  tone: 'blue' | 'emerald' | 'rose' | 'amber' | 'violet'
}) {
  const toneMap: Record<string, string> = {
    blue: 'bg-blue-500/15 text-blue-500',
    emerald: 'bg-emerald-500/15 text-emerald-500',
    rose: 'bg-rose-500/15 text-rose-500',
    amber: 'bg-amber-500/15 text-amber-500',
    violet: 'bg-violet-500/15 text-violet-500'
  }
  return (
    <div className="sa-card p-4 flex items-center justify-between">
      <div>
        <div className="text-xs font-medium text-slate-500 dark:text-slate-400">{label}</div>
        <div className="text-2xl font-bold mt-1">{value}</div>
      </div>
      <div className={`h-9 w-9 rounded-lg flex items-center justify-center ${toneMap[tone]}`}>
        <Icon className="h-4 w-4" />
      </div>
    </div>
  )
}

function MetricMini({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
      <div className="text-slate-500">{label}</div>
      <div className="text-sm font-bold mt-0.5">{value}</div>
    </div>
  )
}

function ChartCard({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <div className="sa-card p-5">
      <div className="mb-4">
        <h2 className="text-sm font-semibold">{title}</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
      </div>
      <div className="h-64">{children}</div>
    </div>
  )
}
