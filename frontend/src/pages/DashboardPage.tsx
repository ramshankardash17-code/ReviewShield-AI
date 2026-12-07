import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Database,
  Eye,
  FileSearch,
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
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from 'recharts'
import { Link } from 'react-router-dom'
import { api, formatApiError } from '../services/api'
import { DashboardSummary, TrendPoint } from '../types'
import { PredictionBadge, RiskScoreBadge, SentimentBadge } from '../components/reviews/RiskBadges'
import ReviewDetailDrawer from '../components/reviews/ReviewDetailDrawer'

const CLASS_COLORS = ['#10B981', '#F43F5E']
const SENTIMENT_COLORS: Record<string, string> = {
  Positive: '#3B82F6',
  Neutral: '#64748B',
  Negative: '#8B5CF6'
}
const RISK_BUCKET_COLORS = ['#10B981', '#F59E0B', '#F97316', '#F43F5E']

export default function DashboardPage() {
  const [category, setCategory] = useState('')
  const [riskBand, setRiskBand] = useState('')
  const [datasetSource, setDatasetSource] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [selectedReviewId, setSelectedReviewId] = useState<number | null>(null)

  const params = {
    ...(category ? { category } : {}),
    ...(riskBand ? { risk_band: riskBand } : {}),
    ...(datasetSource ? { dataset_source: datasetSource } : {}),
    ...(dateFrom ? { date_from: dateFrom } : {}),
    ...(dateTo ? { date_to: dateTo } : {})
  }

  const summaryQuery = useQuery<DashboardSummary>({
    queryKey: ['dashboard-summary', params],
    queryFn: async () => (await api.get('/dashboard/summary', { params })).data
  })

  const trendsQuery = useQuery<TrendPoint[]>({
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
          <span>Loading live database analytics (free-tier backend may take a few seconds to wake)...</span>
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
  const trends = trendsQuery.data || []
  const kpis = summary.kpis

  return (
    <div className="space-y-6">
      {/* Header + Filters */}
      <div className="flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Fraud & Review Intelligence Dashboard</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
            Real-time analytics aggregated from PostgreSQL review predictions and investigation cases.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={datasetSource}
            onChange={(e) => setDatasetSource(e.target.value)}
            className="sa-input w-auto text-xs py-1.5"
            aria-label="Filter by dataset"
          >
            <option value="">All Datasets</option>
            {summary.available_sources.map((src) => (
              <option key={src} value={src}>{src}</option>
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

          <input
            type="date"
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            className="sa-input w-auto text-xs py-1.5"
            aria-label="Date from"
          />
          <input
            type="date"
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            className="sa-input w-auto text-xs py-1.5"
            aria-label="Date to"
          />

          <button type="button" onClick={refetchAll} className="sa-btn-secondary text-xs py-1.5">
            <RefreshCw className={`h-3.5 w-3.5 ${summaryQuery.isFetching ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Demo Dataset Banner */}
      {summary.is_sample_only && (
        <div className="flex items-start gap-3 rounded-xl border border-violet-500/30 bg-violet-500/10 px-4 py-3 text-sm">
          <Database className="h-5 w-5 text-violet-400 shrink-0 mt-0.5" />
          <div className="text-slate-700 dark:text-slate-200">
            <span className="font-semibold">Demonstration Dataset Active:</span> Currently displaying seeded{' '}
            <code className="text-xs px-1.5 py-0.5 rounded bg-slate-200 dark:bg-obsidian-800">sample_demo</code>{' '}
            records scored by the trained Calibrated Linear SVM model. Upload your own CSV in{' '}
            <Link to="/bulk-upload" className="text-blue-500 hover:underline font-medium">
              Bulk Upload
            </Link>{' '}
            or test individual text in{' '}
            <Link to="/analyze" className="text-blue-500 hover:underline font-medium">
              Review Analysis
            </Link>.
          </div>
        </div>
      )}

      {/* Empty State */}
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
            <KpiCard label="Total Analysed" value={kpis.total_reviews} icon={Activity} tone="blue" />
            <KpiCard label="Likely Genuine" value={kpis.likely_genuine_reviews} icon={CheckCircle2} tone="emerald" />
            <KpiCard label="Suspicious" value={kpis.suspicious_reviews} icon={AlertTriangle} tone="rose" />
            <KpiCard label="High-Risk (≥60)" value={kpis.high_risk_reviews} icon={ShieldAlert} tone="amber" />
            <KpiCard label="Avg Risk Score" value={`${kpis.average_risk_score.toFixed(1)}`} icon={TrendingUp} tone="violet" />
            <KpiCard label="Detection Rate" value={`${kpis.detection_rate.toFixed(1)}%`} icon={FileSearch} tone="blue" />
          </div>

          {/* Charts Grid (6 Charts) */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* 1. Review Volume Over Time */}
            <ChartCard title="1. Review Volume Over Time" subtitle="Daily genuine vs. suspicious review volume">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Legend />
                  <Area type="monotone" dataKey="genuine" name="Likely Genuine" stackId="1" stroke="#10B981" fill="#10B981" fillOpacity={0.25} />
                  <Area type="monotone" dataKey="suspicious" name="Suspicious" stackId="1" stroke="#F43F5E" fill="#F43F5E" fillOpacity={0.25} />
                </AreaChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 2. Suspicious vs Genuine Distribution */}
            <ChartCard title="2. Suspicious vs. Likely Genuine" subtitle="Classification share across selected records">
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

            {/* 3. Sentiment Distribution */}
            <ChartCard title="3. Sentiment Distribution (VADER)" subtitle="Sentiment polarity kept independent from fraud labels">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.sentiment_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="sentiment" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Bar dataKey="count" name="Reviews" radius={[6, 6, 0, 0]}>
                    {summary.sentiment_distribution.map((entry) => (
                      <Cell key={entry.sentiment} fill={SENTIMENT_COLORS[entry.sentiment] || '#64748B'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 4. Risk Score Distribution */}
            <ChartCard title="4. Risk Score Distribution" subtitle="Configurable 0-29 Low, 30-59 Mod, 60-79 High, 80-100 Very High">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.risk_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Bar dataKey="count" name="Reviews" radius={[6, 6, 0, 0]}>
                    {summary.risk_distribution.map((entry, idx) => (
                      <Cell key={entry.bucket} fill={RISK_BUCKET_COLORS[idx % RISK_BUCKET_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 5. Product Category Analysis */}
            <ChartCard title="5. Category Breakdown" subtitle="Genuine vs. suspicious review volume per product category">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.category_analysis}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="category" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Legend />
                  <Bar dataKey="genuine" name="Likely Genuine" stackId="a" fill="#3B82F6" />
                  <Bar dataKey="suspicious" name="Suspicious" stackId="a" fill="#8B5CF6" />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* 6. Suspicious Activity Trend */}
            <ChartCard title="6. Average Risk Score Trend" subtitle="Daily mean risk score trajectory">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#94A3B8' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', color: '#F8FAFC' }} />
                  <Line type="monotone" dataKey="avg_risk_score" name="Avg Risk Score" stroke="#8B5CF6" strokeWidth={2.5} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Bottom Section: Recent Suspicious Reviews & Recent Investigation Activity */}
          <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
            <div className="sa-card overflow-hidden xl:col-span-2">
              <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold">Recent Suspicious Reviews</h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Prioritized candidates for analyst triage
                  </p>
                </div>
                <Link to="/reviews" className="text-xs font-medium text-blue-500 hover:underline">
                  Open Explorer →
                </Link>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 dark:bg-obsidian-850 text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
                    <tr>
                      <th className="px-4 py-2.5">Review</th>
                      <th className="px-4 py-2.5">Product</th>
                      <th className="px-4 py-2.5">Sentiment</th>
                      <th className="px-4 py-2.5">Risk</th>
                      <th className="px-4 py-2.5 text-right">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
                    {summary.recent_suspicious_reviews.map((r) => (
                      <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-obsidian-850/60">
                        <td className="px-4 py-3 max-w-xs">
                          <div className="font-medium text-xs text-slate-700 dark:text-slate-200">
                            {r.external_review_id} · {r.rating}★
                          </div>
                          <div className="text-xs text-slate-500 truncate">{r.review_text}</div>
                        </td>
                        <td className="px-4 py-3 text-xs whitespace-nowrap">{r.product_name}</td>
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

            <div className="sa-card p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold">Recent Investigations</h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400">Latest human case activity</p>
                </div>
                <Link to="/investigations" className="text-xs font-medium text-blue-500 hover:underline">
                  View All →
                </Link>
              </div>
              {summary.recent_investigations.length === 0 ? (
                <p className="text-sm text-slate-500">No investigation cases opened yet.</p>
              ) : (
                <div className="space-y-3">
                  {summary.recent_investigations.map((inv) => (
                    <Link
                      key={inv.id}
                      to="/investigations"
                      className="block rounded-lg border border-slate-200 dark:border-slate-800 p-3 hover:border-blue-500/40 transition"
                    >
                      <div className="flex items-center justify-between gap-2 text-xs mb-1">
                        <span className="font-semibold text-blue-500">{inv.status}</span>
                        <span className="text-slate-500">{inv.priority} Priority</span>
                      </div>
                      <div className="text-sm font-medium line-clamp-1">{inv.title}</div>
                    </Link>
                  ))}
                </div>
              )}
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
