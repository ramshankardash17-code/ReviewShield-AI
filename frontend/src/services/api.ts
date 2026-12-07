import axios from 'axios'

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1'

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000 // Allow extra room for Render free-tier cold start wake-up
})

export function formatApiError(err: unknown): string {
  if (axios.isAxiosError(err)) {
    if (err.code === 'ECONNABORTED' || !err.response) {
      return 'Backend service is waking up or unreachable. Please wait a moment and click Retry.'
    }
    const detail = err.response.data?.detail
    if (typeof detail === 'string') return detail
    return `Request failed (${err.response.status})`
  }
  return 'An unexpected error occurred.'
}
