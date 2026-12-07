import React from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import AppLayout from './components/layout/AppLayout'
import DashboardPage from './pages/DashboardPage'
import ReviewAnalysisPage from './pages/ReviewAnalysisPage'
import BulkUploadPage from './pages/BulkUploadPage'
import ReviewExplorerPage from './pages/ReviewExplorerPage'
import InvestigationCenterPage from './pages/InvestigationCenterPage'
import ReviewerBehaviourPage from './pages/ReviewerBehaviourPage'
import NetworkGraphPage from './pages/NetworkGraphPage'
import AssistantPage from './pages/AssistantPage'
import ReportsAndModelsPage from './pages/ReportsAndModelsPage'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<AppLayout />}>
          <Route index element={<DashboardPage />} />
          <Route path="analyze" element={<ReviewAnalysisPage />} />
          <Route path="bulk-upload" element={<BulkUploadPage />} />
          <Route path="reviews" element={<ReviewExplorerPage />} />
          <Route path="investigations" element={<InvestigationCenterPage />} />
          <Route path="reviewers" element={<ReviewerBehaviourPage />} />
          <Route path="network" element={<NetworkGraphPage />} />
          <Route path="assistant" element={<AssistantPage />} />
          <Route path="reports" element={<ReportsAndModelsPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}
