# ReviewShield AI — System Architecture

## 1. Architectural Principles
1. **Human-in-the-Loop Decision Support:** Models output calibrated probabilities and risk tiers (`Normal`, `Potentially Suspicious`, `High Priority for Human Review`)—never definitive accusations of fraud or automated punitive actions.
2. **Data Provenance & Sample Labeling:** All seeded demo data is explicitly tagged (`is_sample = true` / `dataset_source = 'sample_demo'`) so users and analysts always distinguish demonstration data from ingested production or benchmark datasets.
3. **Dataset Integrity:** Labelled corpora (e.g., Deceptive Opinion Spam) are separated from unlabelled corpora (e.g., raw Amazon/Yelp feeds) unless verified labels exist. No synthetic ground-truth labels are fabricated as real.
4. **Leakage-Safe ML Pipeline:** Train/validation/test splits respect reviewer and product grouping where applicable, handle class imbalance, and calibrate output probabilities.

## 2. Layered Component Design
- **Presentation Layer (`frontend/`):** React 18 + Vite + Tailwind CSS + Recharts + Lucide React. Clean Navy/Teal/White BI aesthetic with 12 dedicated modules.
- **API & Orchestration Layer (`backend/app/api/`):** FastAPI REST endpoints with Pydantic v2 validation, JWT authentication, structured logging, and OpenAPI documentation.
- **Persistence Layer (`database/` & `backend/app/models/`):** PostgreSQL-first relational schema (`schema.sql`) with SQLAlchemy 2.0 ORM, Alembic migrations, and SQLite local-dev fallback.
- **Analytical & AI Engines (`backend/app/{nlp,ml,graph,explainability,rag,agents}/`):**
  - NLP Engine: Linguistic stats, sentiment polarity/subjectivity, TF-IDF, Sentence Transformer embeddings.
  - Behaviour Engine: Reviewer frequency, inter-review intervals, rating variance, cross-product similarity.
  - Graph Engine: NetworkX bipartite reviewer-product & review-similarity graphs, community detection.
  - ML/DL Engine: Logistic Regression, Naive Bayes, Random Forest, SVM, XGBoost, and PyTorch neural models across Text-only, Behaviour-only, and Hybrid feature sets.
  - Explainability Engine: SHAP & LIME feature attributions mapped to plain-English explanations.
  - RAG Assistant: Document chunking, vector retrieval (ChromaDB/FAISS), grounded policy & pattern Q&A.
  - Multi-Agent Investigation: LangGraph orchestrator coordinating 7 specialized agents into structured human-review reports.
- **BI Layer (`powerbi/`):** Analytical SQL views, Power BI export datasets, and DAX measure specifications.
