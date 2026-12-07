export interface HealthStatus {
  status: string
  service: string
  environment: string
  database_backend: string
  model_available: boolean
  groq_configured: boolean
}

export interface DatasetMeta {
  id: number
  name: string
  source_filename: string
  total_records: number
  duplicate_count: number
  has_reviewer_ids: boolean
  has_product_ids: boolean
  has_timestamps: boolean
  has_verified_purchase?: boolean
  has_original_labels: boolean
  label_mapping?: Record<string, string> | null
  is_sample: boolean
}

export interface DashboardSummary {
  is_sample_only: boolean
  datasets: DatasetMeta[]
  active_dataset: DatasetMeta | null
  available_categories: string[]
  kpis: {
    total_reviews: number
    likely_genuine_reviews: number
    suspicious_reviews: number
    high_risk_reviews: number
    duplicate_reviews: number
    average_risk_score: number
    detection_rate: number
  }
  class_distribution: { name: string; value: number }[]
  original_label_distribution: { raw_label: string; label: string; count: number }[]
  rating_distribution: { rating: string; numeric_rating: number; count: number }[]
  sentiment_distribution: { sentiment: string; count: number }[]
  risk_distribution: { bucket: string; count: number }[]
  category_analysis: {
    category: string
    total: number
    suspicious: number
    genuine: number
    cg_count: number
    or_count: number
    avg_risk: number
  }[]
  recent_suspicious_reviews: ReviewRow[]
  recent_investigations: {
    id: number
    title: string
    status: string
    priority: string
    updated_at: string
  }[]
  model_performance?: {
    selected_model: string
    model_version: string
    dataset_name: string
    metrics: {
      accuracy: number
      precision: number
      recall: number
      f1: number
      roc_auc: number
      pr_auc: number
      cv_f1_mean?: number
      cv_f1_std?: number
      confusion_matrix: number[][]
      classification_report?: Record<string, any>
    }
    all_models: {
      model_name: string
      is_selected: boolean
      accuracy: number
      precision: number
      recall: number
      f1: number
      roc_auc: number
      pr_auc: number
      cv_f1_mean?: number
    }[]
  } | null
}

export interface TrendsResponse {
  available: boolean
  reason?: string | null
  required_columns: string[]
  points: {
    date: string
    total: number
    suspicious: number
    genuine: number
    avg_risk_score: number
  }[]
}

export interface FactorItem {
  factor: string
  detail: string
  impact: number
}

export interface LimeToken {
  token: string
  weight: number
  direction: string
}

export interface FeatureContribution {
  feature: string
  contribution: number
  direction: string
}

export interface SimilarityMatch {
  similar_review_id: number
  external_review_id?: string
  similarity_score: number
  method: string
  excerpt: string
}

export interface ReviewRow {
  id: number
  external_review_id: string
  dataset_id?: number | null
  reviewer_id?: string | null
  product_id?: string | null
  product_name: string
  category: string
  review_text: string
  rating: number
  review_date?: string | null
  verified_purchase?: boolean | null
  helpful_votes?: number
  sentiment: string
  sentiment_score?: number
  original_label?: string | null
  prediction: string
  risk_score: number
  model_probability?: number | null
  model_version?: string
  explanation_summary?: string | null
  investigation_status?: string
  is_duplicate?: boolean
  duplicate_group_id?: string | null
  dataset_source?: string
  is_sample?: boolean
}

export interface ReviewDetail extends ReviewRow {
  processed_text?: string
  confidence_level?: string
  risk_band?: string
  text_indicators?: Record<string, number | string>
  explanation_details?: {
    summary?: string
    risk_band?: { band: string; range: string }
    risk_increasing_factors?: FactorItem[]
    risk_decreasing_factors?: FactorItem[]
    recommended_next_steps?: string[]
    what_model_cannot_determine?: string
    feature_contributions?: FeatureContribution[]
    lime_tokens?: LimeToken[]
    similarity_matches?: SimilarityMatch[]
  }
  similarity_matches?: SimilarityMatch[]
  reviewer_behaviour?: Record<string, any> | null
  investigations?: {
    id: number
    title: string
    status: string
    priority: string
  }[]
}

export interface BatchSummary {
  batch_id: number
  dataset_id?: number | null
  filename: string
  dataset_name: string
  total_rows: number
  processed_rows: number
  failed_rows: number
  duplicate_rows: number
  suspicious_count: number
  status: string
  error_details?: { row: number; reason: string }[]
  created_at: string
}

export interface InvestigationItem {
  id: number
  title: string
  description?: string | null
  status: string
  priority: string
  human_decision?: string | null
  created_at: string
  updated_at: string
  review_count: number
  reviews: {
    id: number
    external_review_id: string
    product_name: string
    reviewer_id?: string | null
    rating: number
    original_label?: string | null
    prediction: string
    risk_score: number
    review_text: string
  }[]
  notes: { id: number; note: string; created_at: string }[]
}

export interface ReviewerSummary {
  id: number
  external_reviewer_id: string
  total_reviews: number
  average_rating: number
  average_review_length: number
  suspicious_review_count: number
  behaviour_features: Record<string, any>
  risk_profile: string
  dataset_source: string
  is_sample: boolean
}

export interface NetworkData {
  available: boolean
  graph_mode?: 'full_entity' | 'category_similarity'
  dataset_name?: string
  reason?: string | null
  required_columns: string[]
  nodes: {
    id: string
    node_type: 'reviewer' | 'review' | 'product' | 'category'
    label: string
    degree: number
    degree_centrality: number
    community_id: number
    risk_score?: number | null
    prediction?: string | null
    original_label?: string | null
    snippet?: string | null
    category?: string | null
  }[]
  edges: {
    source: string
    target: string
    relationship: string
    weight: number
    method?: string | null
  }[]
  metrics: {
    node_count: number
    edge_count: number
    connected_components: number
    community_count: number
    similarity_edge_count: number
    top_central_nodes: {
      id: string
      label: string
      node_type: string
      degree: number
      degree_centrality: number
    }[]
  }
}
