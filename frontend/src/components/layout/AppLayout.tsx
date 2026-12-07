import React, { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  Bot,
  FileSearch,
  FileSpreadsheet,
  FileText,
  GitFork,
  LayoutDashboard,
  Menu,
  Moon,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sun,
  Users,
  X
} from 'lucide-react'
import { api } from '../../services/api'
import { HealthStatus } from '../../types'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/analyze', label: 'Review Analysis', icon: FileSearch },
  { to: '/bulk-upload', label: 'Bulk Upload', icon: FileSpreadsheet },
  { to: '/reviews', label: 'Review Explorer', icon: Search },
  { to: '/investigations', label: 'Investigation Center', icon: ShieldAlert },
  { to: '/reviewers', label: 'Reviewer Behaviour', icon: Users },
  { to: '/network', label: 'Network Graph', icon: GitFork },
  { to: '/assistant', label: 'AI Assistant', icon: Bot },
  { to: '/reports', label: 'Reports & Models', icon: FileText }
]

export default function AppLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [isDark, setIsDark] = useState(true)

  useEffect(() => {
    const root = document.documentElement
    if (isDark) root.classList.add('dark')
    else root.classList.remove('dark')
  }, [isDark])

  const { data: health, isLoading: healthLoading, isError: healthError } = useQuery<HealthStatus>({
    queryKey: ['health'],
    queryFn: async () => (await api.get('/health')).data,
    retry: 2,
    staleTime: 60000
  })

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900 dark:bg-obsidian-950 dark:text-slate-100">
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 border-r border-slate-200 bg-white dark:border-slate-800/90 dark:bg-obsidian-900 flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200 dark:border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-blue-600 to-violet-600 flex items-center justify-center text-white shadow-sm">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight">ReviewShield AI</div>
              <div className="text-[11px] text-blue-600 dark:text-blue-400 font-medium">
                Fraud Intelligence
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden text-slate-400 hover:text-slate-600 dark:hover:text-white"
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? 'bg-blue-50 text-blue-700 border border-blue-200 dark:bg-blue-500/15 dark:text-blue-300 dark:border-blue-500/30'
                      : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-obsidian-800 dark:hover:text-slate-100'
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            )
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 dark:border-slate-800/80 text-xs text-slate-500 dark:text-slate-400">
          <div className="flex items-center gap-2 font-medium text-slate-700 dark:text-slate-200 mb-1">
            <Activity className="h-3.5 w-3.5 text-violet-500" />
            <span>Decision-Support Notice</span>
          </div>
          <p className="leading-relaxed">
            Risk scores support human triage and never prove fraud automatically.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 border-b border-slate-200 bg-white/80 backdrop-blur dark:border-slate-800/80 dark:bg-obsidian-900/80 px-4 lg:px-6 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-obsidian-800"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="text-xs text-slate-500 dark:text-slate-400 hidden sm:block">
              Explainable Fake Review Detection & Investigation Platform (Public Portfolio Mode)
            </div>
          </div>

          <div className="flex items-center gap-3">
            {/* Live Backend & Model Status Pill */}
            <div className="flex items-center gap-2 rounded-full border border-slate-200 dark:border-slate-700/80 px-3 py-1 text-xs">
              <span
                className={`h-2 w-2 rounded-full ${
                  healthLoading
                    ? 'bg-amber-400 animate-pulse'
                    : healthError
                    ? 'bg-rose-500'
                    : health?.model_available
                    ? 'bg-emerald-500'
                    : 'bg-amber-500'
                }`}
              />
              <span className="text-slate-600 dark:text-slate-300">
                {healthLoading
                  ? 'Waking backend...'
                  : healthError
                  ? 'Backend waking/offline'
                  : health?.model_available
                  ? `API Ready · ${health.database_backend.toUpperCase()}`
                  : 'API Ready · Model Missing'}
              </span>
            </div>

            <button
              type="button"
              onClick={() => setIsDark((prev) => !prev)}
              className="p-2 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-obsidian-800"
              aria-label="Toggle color theme"
              title="Toggle light/dark mode"
            >
              {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-7xl w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
