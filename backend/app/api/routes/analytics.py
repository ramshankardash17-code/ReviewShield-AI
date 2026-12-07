"""Network graph, AI assistant, PDF/CSV report generation, and ML model metadata endpoints."""

from collections import defaultdict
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
    limit: int = Query(default=60, ge=10, le=120),
    min_similarity: float = Query(default=0.75, ge=0.45, le=1.0),
    db: Session = Depends(get_db),
):
    """
    Build NetworkX graph strictly from stored records:
    - Full Reviewer-Review-Product graph when reviewer_id and product_id exist.
    - Category-Review-Similarity graph using real product_category and TF-IDF similarity
      when reviewer_id or product_id are absent (never fabricates entities).
    """
    if dataset_id is None:
        ds = db.query(Dataset).order_by(Dataset.is_sample.asc(), Dataset.id.desc()).first()
        dataset_id = ds.id if ds else None

    ds_obj = db.query(Dataset).filter(Dataset.id == dataset_id).first() if dataset_id is not None else None
    has_entities = bool(ds_obj and ds_obj.has_reviewer_ids and ds_obj.has_product_ids)
    graph_mode = "full_entity" if has_entities else "category_similarity"

    base_q = db.query(Review).options(joinedload(Review.product), joinedload(Review.reviewer))
    if dataset_id is not None:
        base_q = base_q.filter(Review.dataset_id == dataset_id)

    if has_entities:
        reviews = (
            base_q.filter(Review.product_id.isnot(None))
            .order_by(Review.risk_score.desc(), Review.id.desc())
            .limit(limit)
            .all()
        )
    else:
        # Prioritize preserved duplicate groups + highest-risk reviews so similarity clusters are visible
        dup_groups = (
            db.query(Review.duplicate_group_id)
            .filter(
                *([Review.dataset_id == dataset_id] if dataset_id is not None else []),
                Review.is_duplicate.is_(True),
                Review.duplicate_group_id.isnot(None),
            )
            .distinct()
            .limit(20)
            .all()
        )
        dup_group_ids = [g[0] for g in dup_groups if g[0]]
        dup_reviews = (
            base_q.filter(Review.duplicate_group_id.in_(dup_group_ids)).limit(limit // 2).all()
            if dup_group_ids
            else []
        )
        seen_ids = {r.id for r in dup_reviews}
        remaining_slots = max(0, limit - len(dup_reviews))
        top_risk = (
            base_q.filter(Review.id.notin_(seen_ids) if seen_ids else True)
            .order_by(Review.risk_score.desc(), Review.id.asc())
            .limit(remaining_slots)
            .all()
        )
        reviews = dup_reviews + top_risk

    if not reviews:
        return {
            "available": False,
            "graph_mode": graph_mode,
            "reason": "No review records found to construct a network graph.",
            "required_columns": [],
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
            "product_name": r.product.product_name if r.product else None,
            "category": r.product_category,
            "reviewer_id": r.reviewer_id,
            "external_reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else None,
            "risk_score": r.risk_score,
            "prediction": r.prediction,
            "original_label": r.original_label,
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

    # Add edges for preserved duplicate_group_id pairs in the sampled subgraph
    by_dup_grp = defaultdict(list)
    for r in reviews:
        if r.duplicate_group_id:
            by_dup_grp[r.duplicate_group_id].append(r.id)
    for grp_ids in by_dup_grp.values():
        if len(grp_ids) > 1:
            for i in range(len(grp_ids)):
                for j in range(i + 1, len(grp_ids)):
                    stored_edges.append(
                        {
                            "review_id": grp_ids[i],
                            "similar_review_id": grp_ids[j],
                            "similarity_score": 1.0,
                            "method": "normalized_duplicate",
                        }
                    )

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

    net = build_review_network(review_dicts, stored_edges, max_reviews=limit, graph_mode=graph_mode)
    net["available"] = True
    net["dataset_name"] = ds_obj.name if ds_obj else "All Datasets"
    net["reason"] = (
        None
        if has_entities
        else "Showing Category–Review–Similarity graph using real product_category and TF-IDF text similarity (no reviewer_id or product_id fabricated)."
    )
    net["required_columns"] = [] if has_entities else ["reviewer_id", "product_id"]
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
