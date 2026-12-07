import React, { useState } from 'react'
import { Bot, Send, Sparkles } from 'lucide-react'
import { api, formatApiError } from '../services/api'

interface ChatMessage {
  role: 'user' | 'assistant'
  text: string
  llmUsed?: boolean
  fallbackReason?: string | null
  evidenceSummary?: string
}

const SAMPLE_PROMPTS = [
  'Summarise the suspicious reviews in this dataset.',
  'Which products have the highest suspicious-review proportion?',
  'What patterns are common among high-risk reviews?',
  'Compare suspicious and genuine review behaviour.'
]

export default function AssistantPage() {
  const [question, setQuestion] = useState('')
  const [reviewIdFilter, setReviewIdFilter] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: 'assistant',
      text: 'Ask me about review patterns, suspicious products, reviewer behaviour, or specific review IDs (e.g., DEMO-002). Answers are grounded strictly in live PostgreSQL records via TF-IDF RAG and LangGraph.'
    }
  ])
  const [loading, setLoading] = useState(false)

  const sendQuestion = async (promptText: string) => {
    const trimmed = promptText.trim()
    if (!trimmed) return
    setMessages((prev) => [...prev, { role: 'user', text: trimmed }])
    setQuestion('')
    setLoading(true)

    try {
      const payload: { question: string; review_id?: number } = { question: trimmed }
      if (reviewIdFilter && /^\d+$/.test(reviewIdFilter.trim())) {
        payload.review_id = Number(reviewIdFilter.trim())
      }
      const res = await api.post('/assistant/chat', payload)
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: res.data.answer,
          llmUsed: res.data.llm_used,
          fallbackReason: res.data.fallback_reason,
          evidenceSummary: res.data.evidence_summary
        }
      ])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', text: formatApiError(err), llmUsed: false }
      ])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">AI Investigation Assistant</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Powered by LangGraph + TF-IDF RAG + Groq Free API (ChatGroq), with automatic deterministic database fallback when Groq is unconfigured or rate-limited.
        </p>
      </div>

      {/* Quick Prompts & Optional Review Context */}
      <div className="sa-card p-4 space-y-3">
        <div className="flex flex-wrap gap-2">
          {SAMPLE_PROMPTS.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => sendQuestion(p)}
              disabled={loading}
              className="sa-btn-secondary text-xs py-1.5"
            >
              <Sparkles className="h-3 w-3 text-violet-500" />
              {p}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-500">Optional numeric Review DB ID context:</span>
          <input
            type="text"
            value={reviewIdFilter}
            onChange={(e) => setReviewIdFilter(e.target.value)}
            placeholder="e.g. 2"
            className="sa-input w-28 py-1 text-xs"
          />
        </div>
      </div>

      {/* Conversation Feed */}
      <div className="sa-card p-5 space-y-4 min-h-[380px] max-h-[540px] overflow-y-auto">
        {messages.map((m, idx) => (
          <div key={idx} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`max-w-[85%] rounded-xl p-4 text-sm whitespace-pre-wrap ${
                m.role === 'user'
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-100 dark:bg-obsidian-850 border border-slate-200 dark:border-slate-800'
              }`}
            >
              {m.role === 'assistant' && m.llmUsed !== undefined && (
                <div className="flex items-center gap-2 text-[11px] mb-2">
                  <Bot className="h-3.5 w-3.5 text-violet-400" />
                  <span className={m.llmUsed ? 'text-emerald-400 font-semibold' : 'text-amber-400 font-semibold'}>
                    {m.llmUsed ? 'ChatGroq LLM + Grounded RAG' : 'Deterministic Evidence Fallback'}
                  </span>
                  {m.fallbackReason && <span className="text-slate-400">· {m.fallbackReason}</span>}
                </div>
              )}
              <div className="leading-relaxed">{m.text}</div>
              {m.evidenceSummary && (
                <details className="mt-3 text-xs text-slate-500 dark:text-slate-400">
                  <summary className="cursor-pointer font-medium hover:text-blue-400">
                    View Retrieved Database Evidence
                  </summary>
                  <pre className="mt-2 whitespace-pre-wrap rounded bg-slate-200/60 dark:bg-obsidian-900 p-2.5 text-[11px]">
                    {m.evidenceSummary}
                  </pre>
                </details>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Input Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault()
          sendQuestion(question)
        }}
        className="flex gap-2"
      >
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about suspicious reviews, products, or request an investigation summary..."
          className="sa-input flex-1"
        />
        <button type="submit" disabled={loading || !question.trim()} className="sa-btn-primary">
          <Send className="h-4 w-4" />
          {loading ? 'Thinking...' : 'Ask Assistant'}
        </button>
      </form>
    </div>
  )
}
