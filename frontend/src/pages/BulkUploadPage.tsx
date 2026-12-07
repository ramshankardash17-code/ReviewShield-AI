import React, { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertCircle, CheckCircle2, Download, FileSpreadsheet, Upload } from 'lucide-react'
import { api, API_BASE_URL, formatApiError } from '../services/api'
import { BatchSummary } from '../types'

interface CsvPreview {
  filename: string
  detected_columns: string[]
  sampled_row_count: number
  missing_value_counts: Record<string, number>
  preview_rows: Record<string, string>[]
}

const CANONICAL_FIELDS = [
  'review_text',
  'rating',
  'review_id',
  'reviewer_id',
  'product_id',
  'product_name',
  'category',
  'review_date',
  'verified_purchase',
  'helpful_votes'
]

export default function BulkUploadPage() {
  const [file, setFile] = useState<File | null>(null)
  const [datasetName, setDatasetName] = useState('custom_csv_upload')
  const [preview, setPreview] = useState<CsvPreview | null>(null)
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [batchResult, setBatchResult] = useState<BatchSummary | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const batchesQuery = useQuery<BatchSummary[]>({
    queryKey: ['batches'],
    queryFn: async () => (await api.get('/batches')).data
  })

  const handleFileSelect = async (selected: File | null) => {
    setFile(selected)
    setPreview(null)
    setBatchResult(null)
    setError('')
    if (!selected) return

    const fd = new FormData()
    fd.append('file', selected)
    setLoading(true)
    try {
      const res = await api.post<CsvPreview>('/reviews/bulk-preview', fd, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setPreview(res.data)
      const autoMap: Record<string, string> = {}
      CANONICAL_FIELDS.forEach((canon) => {
        const match = res.data.detected_columns.find(
          (c) =>
            c.toLowerCase().replace(/\s+/g, '_') === canon ||
            (canon === 'review_text' && (c.toLowerCase() === 'text_' || c.toLowerCase() === 'text'))
        )
        if (match) autoMap[canon] = match
      })
      setMapping(autoMap)
    } catch (err) {
      setError(formatApiError(err))
    } finally {
      setLoading(false)
    }
  }

  const handleUploadSubmit = async () => {
    if (!file) return
    setError('')
    setLoading(true)
    const fd = new FormData()
    fd.append('file', file)
    fd.append('dataset_name', datasetName || file.name)
    fd.append('column_mapping', JSON.stringify(mapping))

    try {
      const res = await api.post<BatchSummary>('/reviews/bulk-upload', fd, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setBatchResult(res.data)
      batchesQuery.refetch()
    } catch (err) {
      setError(formatApiError(err))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Bulk CSV Review Analysis</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">
          Validate CSV schemas, map columns, process reviews in memory-safe chunks, and inspect row-level validation logs.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-400 flex items-start gap-2.5">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Upload Box */}
      <div className="sa-card p-6 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Dataset Label</label>
            <input
              type="text"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              placeholder="e.g. amazon_electronics_sample"
              className="sa-input"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Select CSV File (Max 10 MB)</label>
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
              className="block w-full text-sm text-slate-400 file:mr-4 file:rounded-lg file:border-0 file:bg-blue-600 file:px-4 file:py-2 file:text-xs file:font-semibold file:text-white hover:file:bg-blue-500"
            />
          </div>
        </div>

        {/* Preview & Mapping */}
        {preview && (
          <div className="space-y-4 border-t border-slate-200 dark:border-slate-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold flex items-center gap-2">
                <FileSpreadsheet className="h-4 w-4 text-blue-500" />
                Preview: {preview.filename} ({preview.sampled_row_count} sampled rows)
              </div>
              <button
                type="button"
                disabled={loading}
                onClick={handleUploadSubmit}
                className="sa-btn-primary text-xs"
              >
                <Upload className="h-3.5 w-3.5" />
                {loading ? 'Processing in Chunks...' : 'Run Batch ML Analysis & Save'}
              </button>
            </div>

            {/* Column Mapping */}
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                Column Mapping (Optional Override)
              </h3>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                {CANONICAL_FIELDS.map((canon) => (
                  <div key={canon}>
                    <label className="block text-[11px] text-slate-400 mb-1">{canon}</label>
                    <select
                      value={mapping[canon] || ''}
                      onChange={(e) => setMapping({ ...mapping, [canon]: e.target.value })}
                      className="sa-input text-xs py-1.5"
                    >
                      <option value="">-- Auto / None --</option>
                      {preview.detected_columns.map((col) => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
            </div>

            {/* Missing Values & Sample Rows */}
            <div className="text-xs text-slate-500 dark:text-slate-400">
              Missing values in sample:{' '}
              {Object.entries(preview.missing_value_counts)
                .map(([col, cnt]) => `${col}: ${cnt}`)
                .join(' · ')}
            </div>

            <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 dark:bg-obsidian-850">
                  <tr>
                    {preview.detected_columns.map((col) => (
                      <th key={col} className="px-3 py-2 font-semibold">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {preview.preview_rows.map((row, i) => (
                    <tr key={i}>
                      {preview.detected_columns.map((col) => (
                        <td key={col} className="px-3 py-2 max-w-[180px] truncate">{row[col]}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Batch Summary Result */}
      {batchResult && (
        <div className="sa-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-5 w-5 text-emerald-500" />
              <h2 className="text-base font-semibold">
                Batch #{batchResult.batch_id} Summary ({batchResult.status.toUpperCase()})
              </h2>
            </div>
            <a
              href={`${API_BASE_URL}/reviews/export`}
              className="sa-btn-secondary text-xs"
            >
              <Download className="h-3.5 w-3.5" />
              Download Results CSV
            </a>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
            <MetricPill label="Total Rows" value={batchResult.total_rows} />
            <MetricPill label="Processed" value={batchResult.processed_rows} />
            <MetricPill label="Suspicious Flagged" value={batchResult.suspicious_count} />
            <MetricPill label="Duplicates" value={batchResult.duplicate_rows} />
            <MetricPill label="Failed Rows" value={batchResult.failed_rows} />
          </div>

          {(batchResult.error_details || []).length > 0 && (
            <div>
              <h3 className="text-xs font-semibold text-amber-500 mb-2">
                Row-Level Validation & Duplicate Log
              </h3>
              <div className="max-h-44 overflow-y-auto rounded-lg border border-slate-200 dark:border-slate-800 divide-y divide-slate-200 dark:divide-slate-800 text-xs">
                {batchResult.error_details?.map((err, idx) => (
                  <div key={idx} className="px-3 py-2 flex justify-between gap-4">
                    <span className="font-mono text-slate-400">Row {err.row}</span>
                    <span className="flex-1 text-slate-600 dark:text-slate-300">{err.reason}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Batch History */}
      <div className="sa-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 font-semibold text-sm">
          Recent Upload Batches
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-obsidian-850 text-slate-500 uppercase">
              <tr>
                <th className="px-4 py-2.5">Batch</th>
                <th className="px-4 py-2.5">Dataset</th>
                <th className="px-4 py-2.5">Processed</th>
                <th className="px-4 py-2.5">Failed</th>
                <th className="px-4 py-2.5">Suspicious</th>
                <th className="px-4 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {(batchesQuery.data || []).length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
                    No CSV batches uploaded yet.
                  </td>
                </tr>
              ) : (
                batchesQuery.data?.map((b) => (
                  <tr key={b.batch_id}>
                    <td className="px-4 py-3 font-medium">#{b.batch_id} · {b.filename}</td>
                    <td className="px-4 py-3">{b.dataset_name}</td>
                    <td className="px-4 py-3">{b.processed_rows}/{b.total_rows}</td>
                    <td className="px-4 py-3">{b.failed_rows}</td>
                    <td className="px-4 py-3">{b.suspicious_count}</td>
                    <td className="px-4 py-3 uppercase font-semibold">{b.status}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

function MetricPill({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
      <div className="text-slate-500">{label}</div>
      <div className="text-lg font-bold mt-0.5">{value}</div>
    </div>
  )
}
