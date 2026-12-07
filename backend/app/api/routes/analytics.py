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
from app.models.entities import Dataset, ModelRun, Review, ReviewSimilarity
from app.schemas.v1 import AssistantChatRequest, ReportGenerateRequest
from app.services.report_service import generate_csv_report, generate_pdf_report

router = APIRouter(tags=["Network, Assistant, Reports & Models"])


@router.get("/network")
def get_network_graph(
    dataset_id: Optional[int] = Query(default=None),
    limit: int = Query(default=80, ge=10, le=150),
    min_similarity: float = Query(default=0.80, ge=0.5, le=1.0),
    db: Session = Depends(get_db),
):
    """
    Build NetworkX reviewer-review-product graph ONLY when real reviewer_id and product_id exist.
    Never fabricates network edges for datasets lacking entity identifiers.
    """
    if dataset_id is None:
        ds = db.query(Dataset).order_by(Dataset.is_sample.asc(), Dataset.id.desc()).first()
        dataset_id = ds.id if ds else None

    if dataset_id is not None:
        ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if ds and (not ds.has_reviewer_ids or not ds.has_product_ids):
            return {
                "available": False,
                "reason": (
                    f"Dataset '{ds.name}' does not contain reviewer_id or product_id columns. "
                    "Reviewer-product relationship graphs cannot be generated without fabricating entities."
                ),
                "required_columns": ["reviewer_id", "product_id"],
                "nodes": [],
                "edges": [],
                "metrics": {
                    "node_count": 0,
                    "edge_count": 0,
                    "connected_components": 0,
                    "community_count": 0,
                    "similarity_edge_count": 0,
                    "top_central_nodes": [],
                },
            }

    query = db.query(Review).options(joinedload(Review.product), joinedload(Review.reviewer))
    if dataset_id is not None:
        query = query.filter(Review.dataset_id == dataset_id)

    reviews = (
        query.filter(Review.product_id.isnot(None))
        .order_by(Review.risk_score.desc(), Review.id.desc())
        .limit(limit)
        .all()
    )
    if not reviews:
        return {
            "available": False,
            "reason": "No stored reviews contain product_id and reviewer_id metadata for network construction.",
            "required_columns": ["reviewer_id", "product_id"],
            "nodes": [],
            "edges": [],
            "metrics": {
                "node_count": 0,
                "edge_count": 0,
                "connected_components": 0,
                "community_count": 0,
                "similarity_edge_count": 0,
                "top_central_nodes": [],
            },
        }

    review_dicts = [
        {
            "id": r.id,
            "external_review_id": r.external_review_id,
            "product_id": r.product_id,
            "product_name": r.product.product_name if r.product else "Unknown",
            "category": r.product_category,
            "reviewer_id": r.reviewer_id,
            "external_reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else None,
            "risk_score": r.risk_score,
            "prediction": r.prediction,
            "rating": r.rating,
            "review_text": r.review_text,
        }
        for r in reviews
    ]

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

    net = build_review_network(review_dicts, stored_edges, max_reviews=limit)
    net["available"] = True
    net["reason"] = None
    net["required_columns"] = []
    return net


@router.post("/assistant/chat")
def assistant_chat(payload: AssistantChatRequest, db: Session = Depends(get_db)):
    """Answer analyst questions using LangGraph + TF-IDF RAG + ChatGroq (with deterministic fallback)."""
    return run_investigation_assistant(db=db, question=payload.question, review_id=payload.review_id)


@router.post("/reports/generate")
def generate_report(payload: ReportGenerateRequest, db: Session = Depends(get_db)):
    """Generate downloadable PDF (ReportLab) or CSV investigation report from live PostgreSQL records."""
    if payload.format == "csv":
        csv_bytes = generate_csv_report(
            db=db,
            investigation_id=payload.investigation_id,
            dataset_id=payload.dataset_id,
        )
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
        dataset_id=payload.dataset_id,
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
        "label_mapping": settings.label_mapping_dict,
    }
    return status_info


@router.get("/models/metrics")
def get_model_metrics(db: Session = Depends(get_db)):
    """Return real evaluation metrics from DB model_runs and evaluation_summary.json."""
    runs = db.query(ModelRun).order_by(ModelRun.is_selected.desc(), ModelRun.id.asc()).all()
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
