# ReviewShield AI
## Explainable Fake Review Detection & Investigation Platform

ReviewShield AI is an end-to-end, portfolio-ready **Fake Review Detection & Investigation Platform** built with **100% free-tier compatible infrastructure** (Render Static Sites + Render Free Web Service + Neon Free PostgreSQL + Groq Free API + GitHub).

> **Decision-Support Disclaimer:** ReviewShield AI is an analytical triage and decision-support tool, **not** an automated accusation system. Model probabilities and risk scores reflect statistical patterns in language and observable metadata—never proof of deceptive intent. Human analysts review evidence and record final decisions separately from ML predictions.

---

## 1. Problem Statement & Objectives
Online marketplaces and businesses face coordinated review manipulation, duplicate promotional spam, and AI-generated deceptive reviews. ReviewShield AI helps trust & safety analysts:
- Classify individual and bulk reviews with calibrated ML probabilities and a 0–100 risk score.
- Inspect why a review was flagged using LIME token weights, linear model contributions, and deterministic risk indicators.
- Detect exact, normalized, and TF-IDF cosine-similar duplicate review clusters.
- Analyse observable reviewer behaviour (frequency, rating deviation, extreme rating ratio, product diversity).
- Explore Reviewer–Review–Product relationships via interactive NetworkX graph visualizations.
- Triage cases in an Investigation Center and export ReportLab PDF / CSV reports.
- Query dataset evidence conversationally via LangGraph + TF-IDF RAG + Groq Free API (with deterministic fallback).

---

## 2. Key Features
- **Zero-Login Portfolio Mode:** Opens directly on the live analytics dashboard (not intended for confidential customer PII).
- **9 Functional Modules:** Main Dashboard (6 live charts + filters), Individual Review Analysis (Risk Gauge + LIME), Bulk CSV Upload (Preview, Column Mapping, Chunked Processing, Row-Error Log), Review Explorer (Search/Sort/Filter/Drawer/CSV Export), Investigation Center (Cases, Notes, Separate Human Decisions), Reviewer Behaviour Analysis, Interactive Network Graph, AI Investigation Assistant, and PDF/CSV Report & Model Metrics Center.
- **Free-Tier Optimized:** Compact `0.265 MB` `joblib` TF-IDF + Calibrated Linear SVM model bundle, chunked CSV parsing, bounded similarity comparisons, `NullPool` Neon PostgreSQL pooling, and deterministic fallback if Groq API is unavailable or rate-limited.

---

## 3. Architecture Diagram

```mermaid
flowchart LR
    U[Analyst Browser] --> FE[React + TypeScript + Vite\nRender Static Site]
    FE -->|VITE_API_BASE_URL\nHTTPS REST /api/v1| API[FastAPI + Uvicorn\nRender Free Web Service]

    subgraph Backend Intelligence Layer
        API --> ML[Scikit-Learn ML + LIME\nml_artifacts/reviewshield_model.joblib]
        API --> NLP[Preprocessing + VADER Sentiment\n+ TF-IDF Similarity]
        API --> GX[NetworkX Graph Engine]
        API --> RAG[LangGraph + TF-IDF RAG]
        API --> PDF[ReportLab PDF & CSV Exporter]
    end

    API <-->|SQLAlchemy + psycopg SSL| DB[(Neon Free PostgreSQL)]
    RAG -->|Optional LLM Synthesis| GROQ[Groq Free API\nChatGroq]
    RAG -.->|If key missing / rate limited| FB[Deterministic Evidence Fallback]
```

---

## 4. Technology Stack
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, React Router, TanStack React Query, Axios, Lucide React
- **Backend:** Python, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0, Alembic, `psycopg[binary]`
- **Machine Learning & Explainability:** Scikit-learn, Pandas, NumPy, SciPy, VADER (`vaderSentiment`), LIME, NetworkX, Joblib
- **GenAI & Reporting:** LangChain (`langchain-core`, `langchain-groq`), LangGraph, ReportLab
- **Hosting (Free Tier Only):** GitHub, Render Static Sites, Render Free Web Service, Neon Free PostgreSQL, Groq Free API

---

## 5. ML Pipeline, Feature Engineering & Model Comparison

### Dataset (`mexwell/fake-reviews-dataset`)
- **Source:** Kaggle (`mexwell/fake-reviews-dataset`, loaded via `kagglehub`)
- **Size:** 40,432 reviews (40,390 after cleaned-text deduplication to prevent train/test leakage) across 10 product categories.
- **Labels:** `CG` (Computer-Generated / Suspicious) vs `OR` (Original / Likely Genuine).
- **Feature Engineering:**
  - **Text & Linguistic:** TF-IDF (1–2 n-grams, 8,000 max features), character length, word count, sentence count, average word length, repeated word ratio, unique word ratio, exclamation/question counts, capitalization ratio, all-caps words, first-person pronoun ratio, promotional phrase count, digit ratio.
  - **Sentiment & Metadata:** VADER compound polarity (`-1` to `+1`), numeric star rating (`1–5`), rating extremity (`1★/5★`), verified-purchase flag, and rating–sentiment mismatch.
  - **Behavioural (computed dynamically when reviewer history exists):** Reviews per reviewer, average rating, rating standard deviation, review frequency/day, extreme rating percentage, duplicate review frequency, product diversity, and timing pattern.

### Real Model Evaluation Results (80/20 Deduplicated Stratified Split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated Linear SVM** *(Selected)* | **95.47%** | **95.56%** | **95.37%** | **95.46%** | **0.9902** | **0.9906** |
| Logistic Regression | 94.75% | 95.22% | 94.23% | 94.72% | 0.9885 | 0.9891 |
| Random Forest | 90.62% | 94.01% | 86.74% | 90.23% | 0.9731 | 0.9748 |
| Multinomial Naive Bayes | 89.54% | 89.36% | 89.74% | 89.55% | 0.9667 | 0.9691 |

- **Cross-Category Generalization (`GroupShuffleSplit` on unseen product categories):** `F1 = 0.9315`, `ROC-AUC = 0.9797`, `PR-AUC = 0.9799`.
- **Selection Rationale:** Calibrated Linear SVM achieved the highest F1-score (`0.9546`) and PR-AUC (`0.9906`) while producing a `0.265 MB` artifact bundle suitable for Render's 512 MB free tier.

---

## 6. Score Interpretation & Explainability
- **Model Prediction:** Statistical classification (`Likely Genuine` vs `Suspicious`).
- **Model Probability:** Calibrated sigmoid probability (`0.0–1.0`) from the classifier—not the literal probability that a human committed fraud.
- **Risk Score (`0–100`):** Combines calibrated ML probability with similarity and reviewer-burst signals:
  - `0–29`: Low risk
  - `30–59`: Moderate risk
  - `60–79`: High risk
  - `80–100`: Very high risk
- **Sentiment Score (`-1.0` to `+1.0`):** VADER polarity (`Positive`, `Neutral`, `Negative`). Negative sentiment is never treated as proof of fraud.
- **Human Investigation Outcome:** Recorded independently (`Confirmed Genuine`, `Needs Further Monitoring`, `Suspicious - Action Recommended`, `Inconclusive`).

---

## 7. Database Schema
Managed via SQLAlchemy 2.0 & Alembic (`backend/app/models/entities.py`):
- `reviews` (indexed by `risk_score`, `prediction`, `sentiment`, `review_date`, `product_id`, `reviewer_id`)
- `reviewers` (aggregate stats + `behaviour_features` JSON)
- `products` (category, total reviews, average rating, suspicious count)
- `investigations`, `investigation_reviews`, `investigation_notes`
- `batches` (chunked CSV ingestion status and row error logs)
- `model_runs` (persisted real evaluation runs)
- `review_similarity` (pairwise exact, normalized, and TF-IDF cosine matches)

---

## 8. API Endpoints (`/api/v1`)
- `GET /api/v1/health` — Service, DB dialect, ML model, and Groq availability
- `GET /api/v1/dashboard/summary` & `GET /api/v1/dashboard/trends`
- `GET /api/v1/reviews`, `GET /api/v1/reviews/export`, `GET /api/v1/reviews/{review_id}`
- `POST /api/v1/reviews/analyze`
- `POST /api/v1/reviews/bulk-preview`, `POST /api/v1/reviews/bulk-upload`, `GET /api/v1/batches`, `GET /api/v1/batches/{batch_id}`
- `GET /api/v1/reviewers`, `GET /api/v1/reviewers/{reviewer_id}`
- `GET /api/v1/products`, `GET /api/v1/products/{product_id}`
- `GET /api/v1/investigations`, `GET /api/v1/investigations/signals`, `POST /api/v1/investigations`, `GET/PATCH /api/v1/investigations/{id}`, `POST /api/v1/investigations/{id}/notes`
- `GET /api/v1/network`
- `POST /api/v1/assistant/chat`
- `POST /api/v1/reports/generate`
- `GET /api/v1/models/status`, `GET /api/v1/models/metrics`

---

## 9. Local Installation & Running

### 1. Environment Setup
```powershell
Copy-Item .env.example .env
```
By default `.env` uses `sqlite:///./reviewshield.db` for zero-setup local runs. To connect to Neon PostgreSQL locally, set `DATABASE_URL` in `.env`.

### 2. Model Training (Already pre-trained in `ml_artifacts/`, reproducible anytime)
```powershell
backend\.venv\Scripts\python.exe scripts\train_models.py
```

### 3. Database Migrations & Seed
```powershell
cd backend
..\backend\.venv\Scripts\alembic.exe upgrade head
cd ..
backend\.venv\Scripts\python.exe scripts\seed_db.py
```

### 4. Start Backend & Frontend
```powershell
# Terminal 1 (from repo root)
backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 5. Run Tests
```powershell
backend\.venv\Scripts\pytest.exe backend\tests\test_api_and_ml.py -v
cd frontend; npm run build
```

---

## 10. Free-Tier Deployment Guide (GitHub + Neon + Render + Groq)

### Step A: Push to GitHub
```bash
git init
git add .
git commit -m "Initial ReviewShield AI release"
git branch -M main
git remote add origin https://github.com/<YOUR_USER>/ReviewShield-AI.git
git push -u origin main
```

### Step B: Create Neon Free PostgreSQL Database
1. Sign up at [neon.tech](https://neon.tech) (no credit card required).
2. Create a new project (`reviewshield-db`) and copy the **Connection String** (format: `postgresql://user:password@ep-xxxx.aws.neon.tech/neondb?sslmode=require`).
3. Run Alembic migrations against Neon once from your local terminal:
   ```powershell
   $env:DATABASE_URL="postgresql+psycopg://<YOUR_NEON_USER>:<PASSWORD>@<HOST>/<DB>?sslmode=require"
   cd backend
   ..\backend\.venv\Scripts\alembic.exe upgrade head
   cd ..
   backend\.venv\Scripts\python.exe scripts\seed_db.py
   ```

### Step C: Optional Groq Free API Key
1. Create a free API key at [console.groq.com](https://console.groq.com/keys) (no credit card required).
2. If omitted or rate-limited, the AI Assistant automatically falls back to deterministic database-backed evidence summaries.

### Step D: Deploy Backend on Render Free Web Service
1. Create a new **Web Service** on Render connected to your GitHub repo (or use **Blueprints** with `render.yaml`).
2. **Root Directory:** `backend`
3. **Build Command:** `pip install -r requirements.txt`
4. **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. **Environment Variables:**
   - `DATABASE_URL` = your Neon connection string (`postgresql+psycopg://...?sslmode=require`)
   - `GROQ_API_KEY` = your Groq key (optional)
   - `FRONTEND_ORIGIN` = `https://<your-frontend-name>.onrender.com`
   - `MODEL_PATH` = `../ml_artifacts`
   - `ENVIRONMENT` = `production`
   - `SEED_DEMO_DATA` = `true`

### Step E: Deploy Frontend on Render Static Sites
1. Create a new **Static Site** on Render connected to the same GitHub repo.
2. **Root Directory:** `frontend`
3. **Build Command:** `npm install && npm run build`
4. **Publish Directory:** `dist`
5. **Environment Variable:**
   - `VITE_API_BASE_URL` = `https://<your-backend-name>.onrender.com/api/v1`
6. **Rewrite Rule (for React Router SPA):** Source `/*` → Destination `/index.html` (already included in `render.yaml` and `frontend/public/_redirects`).

---

## 11. Free-Tier Limitations & Future Improvements
- **Render Free Web Service Cold Starts:** Spins down after 15 minutes of inactivity; the first request can take 30–50 seconds. The frontend shows a friendly wake-up status and uses a 45-second timeout.
- **Memory Constraints (512 MB RAM):** Pairwise similarity and NetworkX graph rendering are bounded (`max_reviews=120`–`400`), and CSV uploads are chunked (`MAX_UPLOAD_SIZE_MB=10`).
- **Groq Rate Limits:** Free tier enforces requests-per-minute/token caps; ReviewShield AI catches API errors and seamlessly returns deterministic grounded answers.
- **Public Portfolio Scope:** Because authentication is intentionally omitted per portfolio requirements, do not upload confidential or personally identifiable customer records.
- **Future Improvements:** Multilingual transformer support, scheduled background batch jobs, and active-learning analyst feedback loops.
