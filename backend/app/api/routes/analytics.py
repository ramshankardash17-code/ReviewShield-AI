"""Network graph, AI assistant, PDF/CSV report generation, and ML model metadata endpoints."""

import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session, joinedload

from app.agents.investigation_workflow import run_investigation_assistant
from app.core.config import get_settings
from app.database.session import get_db
from app.ml.graph_analysis import build_review_network
from app.ml.prediction import get_predictor
from app.ml.similarity import compute_pairwise_similarity_edges
from app.models.entities import ModelRun, Review, ReviewSimilarity
from app.schemas.v1 import AssistantChatRequest, ReportGenerateRequest
from app.services.report_service import generate_csv_report, generate_pdf_report

router = APIRouter(tags=["Network, Assistant, Reports & Models"])


@router.get("/network")
def get_network_graph(
    limit: int = Query(default=80, ge=10, le=150),
    min_similarity: float = Query(default=0.80, ge=0.5, le=1.0),
    db: Session = Depends(get_db),
):
    """Build and return NetworkX reviewer-review-product + similarity relationship graph."""
    reviews = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .order_by(Review.risk_score.desc(), Review.id.desc())
        .limit(limit)
        .all()
    )
    review_dicts = [
        {
            "id": r.id,
            "external_review_id": r.external_review_id,
            "product_id": r.product_id,
            "product_name": r.product.product_name if r.product else "Unknown",
            "category": r.product.category if r.product else "General",
            "reviewer_id": r.reviewer_id,
            "external_reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else None,
            "risk_score": r.risk_score,
            "prediction": r.prediction,
            "rating": r.rating,
            "review_text": r.review_text,
        }
        for r in reviews
    ]

    # Combine stored similarity rows with on-demand pairwise check for the displayed subgraph
    stored_edges = [
        {
            "review_id": s.review_id,
            "similar_review_id": s.similar_review_id,
            "similarity_score": s.similarity_score,
            "method": s.method,
        }
        for s in db.query(ReviewSimilarity).filter(ReviewSimilarity.similarity_score >= min_similarity).all()
    ]
    computed_edges = compute_pairwise_similarity_edges(
        [(r.id, r.review_text) for r in reviews],
        threshold=min_similarity,
        max_reviews=limit,
    )

    seen_pairs = {tuple(sorted((e["review_id"], e["similar_review_id"]))) for e in stored_edges}
    for e in computed_edges:
        pair = tuple(sorted((e["review_id"], e["similar_review_id"])))
        if pair not in seen_pairs:
            stored_edges.append(e)
            seen_pairs.add(pair)

    return build_review_network(review_dicts, stored_edges, max_reviews=limit)


@router.post("/assistant/chat")
def assistant_chat(payload: AssistantChatRequest, db: Session = Depends(get_db)):
    """Answer analyst questions using LangGraph + TF-IDF RAG + ChatGroq (with deterministic fallback)."""
    return run_investigation_assistant(db=db, question=payload.question, review_id=payload.review_id)


@router.post("/reports/generate")
def generate_report(payload: ReportGenerateRequest, db: Session = Depends(get_db)):
    """Generate downloadable PDF (ReportLab) or CSV investigation report from live DB records."""
    if payload.format == "csv":
        csv_bytes = generate_csv_report(db=db, investigation_id=payload.investigation_id)
        return Response(
            content=csv_bytes,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=reviewshield_report.csv"},
        )

    pdf_bytes = generate_pdf_report(
        db=db,
        title=payload.title,
        investigation_id=payload.investigation_id,
        review_id=payload.review_id,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=reviewshield_investigation_report.pdf"},
    )


@router.get("/models/status")
def get_model_status():
    """Return current ML artifact availability and version info."""
    predictor = get_predictor()
    settings = get_settings()
    status_info = predictor.get_status()
    status_info["thresholds"] = {
        "low_max": settings.RISK_LOW_THRESHOLD - 1,
        "moderate_max": settings.RISK_MODERATE_THRESHOLD - 1,
        "high_max": settings.RISK_HIGH_THRESHOLD - 1,
        "similarity_threshold": settings.SIMILARITY_THRESHOLD,
    }
    return status_info


@router.get("/models/metrics")
def get_model_metrics(db: Session = Depends(get_db)):
    """Return real evaluation metrics from DB model_runs and/or evaluation_summary.json."""
    runs = db.query(ModelRun).order_by(ModelRun.is_selected.desc(), ModelRun.created_at.desc()).all()
    summary_path = Path(get_settings().MODEL_PATH) / "evaluation_summary.json"
    summary_json = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else None
    )
    return {
        "runs": [
            {
                "id": r.id,
                "model_name": r.model_name,
                "model_version": r.model_version,
                "dataset_name": r.dataset_name,
                "evaluation_metrics": r.evaluation_metrics,
                "is_selected": r.is_selected,
                "created_at": r.created_at.isoformat(),
            }
            for r in runs
        ],
        "evaluation_summary": summary_json,
    }
