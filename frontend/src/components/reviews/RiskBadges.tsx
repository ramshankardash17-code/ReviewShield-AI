import React from 'react'

export function getRiskBand(score: number): { label: string; colorClass: string; barColor: string } {
  if (score < 30) {
    return {
      label: 'Low Risk',
      colorClass: 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30',
      barColor: '#10B981'
    }
  }
  if (score < 60) {
    return {
      label: 'Moderate Risk',
      colorClass: 'bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30',
      barColor: '#F59E0B'
    }
  }
  if (score < 80) {
    return {
      label: 'High Risk',
      colorClass: 'bg-orange-500/15 text-orange-600 dark:text-orange-400 border-orange-500/30',
      barColor: '#F97316'
    }
  }
  return {
    label: 'Very High Risk',
    colorClass: 'bg-rose-500/15 text-rose-600 dark:text-rose-400 border-rose-500/30',
    barColor: '#F43F5E'
  }
}

export function PredictionBadge({ prediction }: { prediction: string }) {
  const isSuspicious = prediction === 'Suspicious'
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${
        isSuspicious
          ? 'bg-rose-500/15 text-rose-600 dark:text-rose-300 border-rose-500/30'
          : 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border-emerald-500/30'
      }`}
    >
      {prediction}
    </span>
  )
}

export function RiskScoreBadge({ score }: { score: number }) {
  const band = getRiskBand(score)
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-semibold ${band.colorClass}`}>
      <span>{score.toFixed(1)}</span>
      <span className="font-normal opacity-80">· {band.label}</span>
    </span>
  )
}

export function SentimentBadge({ sentiment }: { sentiment: string }) {
  const map: Record<string, string> = {
    Positive: 'bg-blue-500/15 text-blue-600 dark:text-blue-300 border-blue-500/30',
    Neutral: 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30',
    Negative: 'bg-violet-500/15 text-violet-600 dark:text-violet-300 border-violet-500/30'
  }
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium ${map[sentiment] || map.Neutral}`}>
      {sentiment}
    </span>
  )
}

export function RiskGauge({ score }: { score: number }) {
  const band = getRiskBand(score)
  const clamped = Math.max(0, Math.min(100, score))
  const radius = 58
  const circumference = Math.PI * radius
  const strokeDashoffset = circumference - (clamped / 100) * circumference

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 150 90" className="w-44 h-28">
        <path
          d="M 17 75 A 58 58 0 0 1 133 75"
          fill="none"
          stroke="currentColor"
          className="text-slate-200 dark:text-slate-800"
          strokeWidth="12"
          strokeLinecap="round"
        />
        <path
          d="M 17 75 A 58 58 0 0 1 133 75"
          fill="none"
          stroke={band.barColor}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
        />
        <text
          x="75"
          y="63"
          textAnchor="middle"
          className="fill-slate-900 dark:fill-white text-2xl font-bold"
          fontSize="24"
          fontWeight="700"
        >
          {clamped.toFixed(0)}
        </text>
        <text
          x="75"
          y="80"
          textAnchor="middle"
          className="fill-slate-500 dark:fill-slate-400"
          fontSize="10"
        >
          {band.label} (0-100)
        </text>
      </svg>
    </div>
  )
}
