import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { BarChart3, CheckCircle2, Download, FileText } from 'lucide-react'
import { api, formatApiError } from '../services/api'
import { InvestigationItem } from '../types'

interface ModelRun {
  id: number
  model_name: string
  model_version: string
  dataset_name: string
  is_selected: boolean
  evaluation_metrics: {
    accuracy: number
    precision: number
    recall: number
    f1: number
    roc_auc: number
    pr_auc: number
    confusion_matrix: number[][]
    split_strategy?: string
    selection_rationale?: string
    cross_category_generalization?: {
      held_out_categories: string[]
      metrics: { f1: number; roc_auc: number; pr_auc: number }
    }
  }
}

export default function ReportsAndModelsPage() {
  const [title, setTitle] = useState('ReviewShield AI Investigation Report')
  const [investigationId, setInvestigationId] = useState('')
  const [downloading, setDownloading] = useState(false)
  const [error, setError] = useState('')

  const invQuery = useQuery<InvestigationItem[]>({
    queryKey: ['investigations'],
    queryFn: async () => (await api.get('/investigations')).data
  })

  const modelsQuery = useQuery<{ runs: ModelRun[]; evaluation_summary: any }>({
    queryKey: ['model-metrics'],
    queryFn: async () => (await api.get('/models/metrics')).data
  })

  const downloadReport = async (format: 'pdf' | 'csv') => {
    setError('')
    setDownloading(true)
    try {
      const res = await api.post(
        '/reports/generate',
        {
          title,
          format,
          investigation_id: investigationId ? Number(investigationId) : null
        },
        { responseType: 'blob' }
      )
      const blob = new Blob([res.data], {
        type: format === 'pdf' ? 'application/pdf' : 'text/csv'
      })
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = format === 'pdf' ? 'reviewshield_investigation_report.pdf' : 'reviewshield_report.csv'
      document.body.appendChild(a)
      a.click()
      a.remove()
      window.URL.revokeObjectURL(url)
    } catch (err) {
      setError(formatApiError(err))
    } finally {
      setDownloading(false)
    }
  }

  const runs = modelsQuery.data?.runs || []

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Report Generation & Model Performance</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Export ReportLab PDF and CSV investigation briefs from live PostgreSQL data, and inspect verified ML evaluation metrics.
        </p>
      </div>

      {/* Report Generator */}
      <div className="sa-card p-5 space-y-4">
        <div className="flex items-center gap-2 text-base font-semibold">
          <FileText className="h-4 w-4 text-blue-500" />
          Generate Investigation Report (PDF / CSV)
        </div>

        {error && (
          <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-400">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Report Title</label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="sa-input"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">
              Scope to Investigation Case (Optional)
            </label>
            <select
              value={investigationId}
              onChange={(e) => setInvestigationId(e.target.value)}
              className="sa-input"
            >
              <option value="">All Dataset Findings & Top Suspicious Reviews</option>
              {(invQuery.data || []).map((inv) => (
                <option key={inv.id} value={inv.id}>
                  Case #{inv.id}: {inv.title} ({inv.status})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap gap-3">
          <button type="button" disabled={downloading} onClick={() => downloadReport('pdf')} className="sa-btn-primary">
            <Download className="h-4 w-4" />
            {downloading ? 'Generating...' : 'Download PDF Report (ReportLab)'}
          </button>
          <button type="button" disabled={downloading} onClick={() => downloadReport('csv')} className="sa-btn-secondary">
            <Download className="h-4 w-4" />
            Download CSV Export
          </button>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="sa-card overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-violet-500" />
              Trained ML Model Comparison (Real Evaluation Metrics)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Evaluated on deduplicated stratified holdout from mexwell/fake-reviews-dataset (Kaggle).
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-obsidian-850 text-slate-500 uppercase">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Accuracy</th>
                <th className="px-4 py-3">Precision</th>
                <th className="px-4 py-3">Recall</th>
                <th className="px-4 py-3">F1-Score</th>
                <th className="px-4 py-3">ROC-AUC</th>
                <th className="px-4 py-3">PR-AUC</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-6 text-center text-slate-500">
                    No trained model evaluations recorded yet. Run scripts/train_models.py.
                  </td>
                </tr>
              ) : (
                runs.map((r) => {
                  const m = r.evaluation_metrics
                  return (
                    <tr key={r.id} className={r.is_selected ? 'bg-blue-500/5' : ''}>
                      <td className="px-4 py-3 font-semibold">{r.model_name}</td>
                      <td className="px-4 py-3">{(m.accuracy * 100).toFixed(2)}%</td>
                      <td className="px-4 py-3">{(m.precision * 100).toFixed(2)}%</td>
                      <td className="px-4 py-3">{(m.recall * 100).toFixed(2)}%</td>
                      <td className="px-4 py-3 font-bold text-blue-400">{(m.f1 * 100).toFixed(2)}%</td>
                      <td className="px-4 py-3">{m.roc_auc.toFixed(4)}</td>
                      <td className="px-4 py-3">{m.pr_auc.toFixed(4)}</td>
                      <td className="px-4 py-3">
                        {r.is_selected ? (
                          <span className="inline-flex items-center gap-1 text-emerald-400 font-semibold">
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            Selected Production Model
                          </span>
                        ) : (
                          <span className="text-slate-400">Benchmark</span>
                        )}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
