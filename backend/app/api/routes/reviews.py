"""Reviews explorer, single-review ML analysis, chunked CSV bulk upload, and batches endpoints."""

import json
import os
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
import pandas as pd
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.database.session import get_db
from app.ml.prediction import get_predictor
from app.ml.similarity import find_similar_reviews_for_target
from app.models.entities import Batch, InvestigationReview, Review, ReviewSimilarity
from app.schemas.v1 import AnalyzeReviewRequest
from app.services.review_service import analyze_and_persist_review, process_csv_upload_in_chunks

router = APIRouter(tags=["Reviews & Batches"])


def _review_investigation_status(review: Review) -> str:
    if not review.investigation_links:
        return "Unassigned"
    latest_link = max(review.investigation_links, key=lambda l: l.created_at)
    return latest_link.investigation.status if latest_link.investigation else "New"


def _serialize_review_row(r: Review) -> Dict[str, Any]:
    return {
        "id": r.id,
        "external_review_id": r.external_review_id,
        "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else None,
        "reviewer_db_id": r.reviewer_id,
        "product_id": r.product.external_product_id if r.product else None,
        "product_db_id": r.product_id,
        "product_name": r.product.product_name if r.product else "Unknown",
        "category": r.product.category if r.product else "General",
        "review_text": r.review_text,
        "rating": r.rating,
        "review_date": r.review_date.isoformat(),
        "verified_purchase": r.verified_purchase,
        "helpful_votes": r.helpful_votes,
        "sentiment": r.sentiment,
        "sentiment_score": r.sentiment_score,
        "prediction": r.prediction,
        "risk_score": r.risk_score,
        "model_probability": r.model_probability,
        "model_version": r.model_version,
        "explanation_summary": r.explanation_summary,
        "investigation_status": _review_investigation_status(r),
        "dataset_source": r.dataset_source,
        "is_sample": r.is_sample,
    }


def _query_filtered_reviews(
    db: Session,
    search: Optional[str],
    prediction: Optional[str],
    sentiment: Optional[str],
    product_id: Optional[str],
    risk_min: Optional[float],
    risk_max: Optional[float],
    date_from: Optional[str],
    date_to: Optional[str],
    sort_by: str,
    sort_dir: str,
) -> List[Review]:
    query = db.query(Review).options(
        joinedload(Review.product),
        joinedload(Review.reviewer),
        joinedload(Review.investigation_links).joinedload(InvestigationReview.investigation),
    )

    if prediction:
        query = query.filter(Review.prediction == prediction)
    if sentiment:
        query = query.filter(Review.sentiment == sentiment)
    if risk_min is not None:
        query = query.filter(Review.risk_score >= risk_min)
    if risk_max is not None:
        query = query.filter(Review.risk_score <= risk_max)
    if search:
        pat = f"%{search.strip()}%"
        query = query.filter(Review.review_text.ilike(pat) | Review.external_review_id.ilike(pat))

    rows = query.all()

    if product_id:
        rows = [r for r in rows if r.product and (r.product.external_product_id == product_id or str(r.product_id) == product_id)]
    if date_from:
        rows = [r for r in rows if r.review_date.strftime("%Y-%m-%d") >= date_from]
    if date_to:
        rows = [r for r in rows if r.review_date.strftime("%Y-%m-%d") <= date_to]

    reverse = sort_dir.lower() == "desc"
    key_map = {
        "risk_score": lambda r: r.risk_score,
        "rating": lambda r: r.rating,
        "review_date": lambda r: r.review_date,
        "sentiment_score": lambda r: r.sentiment_score,
        "id": lambda r: r.id,
    }
    rows.sort(key=key_map.get(sort_by, key_map["review_date"]), reverse=reverse)
    return rows


@router.get("/reviews")
def list_reviews(
    search: Optional[str] = Query(default=None),
    prediction: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    product_id: Optional[str] = Query(default=None),
    risk_min: Optional[float] = Query(default=None, ge=0, le=100),
    risk_max: Optional[float] = Query(default=None, ge=0, le=100),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    sort_by: str = Query(default="review_date"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """Searchable, filterable, sortable, and paginated review explorer endpoint."""
    rows = _query_filtered_reviews(
        db, search, prediction, sentiment, product_id, risk_min, risk_max, date_from, date_to, sort_by, sort_dir
    )
    total = len(rows)
    start = (page - 1) * page_size
    items = [_serialize_review_row(r) for r in rows[start : start + page_size]]
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items,
    }


@router.get("/reviews/export")
def export_reviews_csv(
    search: Optional[str] = Query(default=None),
    prediction: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    product_id: Optional[str] = Query(default=None),
    risk_min: Optional[float] = Query(default=None, ge=0, le=100),
    risk_max: Optional[float] = Query(default=None, ge=0, le=100),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Export filtered reviews as a downloadable CSV."""
    rows = _query_filtered_reviews(
        db, search, prediction, sentiment, product_id, risk_min, risk_max, date_from, date_to, "risk_score", "desc"
    )
    serialized = [_serialize_review_row(r) for r in rows]
    csv_bytes = pd.DataFrame(serialized).to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=reviewshield_reviews_export.csv"},
    )


@router.get("/reviews/{review_id}")
def get_review_detail(review_id: int, db: Session = Depends(get_db)):
    """Return full prediction, LIME/feature explanations, similarity matches, and reviewer summary."""
    r = (
        db.query(Review)
        .options(
            joinedload(Review.product),
            joinedload(Review.reviewer),
            joinedload(Review.investigation_links).joinedload(InvestigationReview.investigation),
        )
        .filter(Review.id == review_id)
        .first()
    )
    if not r:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review not found.")

    stored_sims = db.query(ReviewSimilarity).filter(ReviewSimilarity.review_id == r.id).all()
    similarity_matches = []
    for s in stored_sims:
        other = db.query(Review).filter(Review.id == s.similar_review_id).first()
        similarity_matches.append(
            {
                "similar_review_id": s.similar_review_id,
                "external_review_id": other.external_review_id if other else f"#{s.similar_review_id}",
                "similarity_score": s.similarity_score,
                "method": s.method,
                "excerpt": other.review_text[:180] if other else "",
            }
        )

    data = _serialize_review_row(r)
    data["processed_text"] = r.processed_text
    data["explanation_details"] = r.explanation_details or {}
    data["similarity_matches"] = similarity_matches
    data["reviewer_behaviour"] = r.reviewer.behaviour_features if r.reviewer else None
    data["investigations"] = [
        {
            "id": link.investigation.id,
            "title": link.investigation.title,
            "status": link.investigation.status,
            "priority": link.investigation.priority,
        }
        for link in r.investigation_links
        if link.investigation
    ]
    return data


@router.post("/reviews/analyze")
def analyze_single_review(payload: AnalyzeReviewRequest, db: Session = Depends(get_db)):
    """Analyse an individual review with the trained ML model, VADER sentiment, LIME, and similarity check."""
    predictor = get_predictor()
    if not predictor.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained ML model is unavailable. Run scripts/train_models.py to generate model artifacts.",
        )

    if payload.save_to_db:
        review = analyze_and_persist_review(
            db=db,
            review_text=payload.review_text,
            rating=payload.rating,
            external_product_id=payload.product_id,
            product_name=payload.product_name,
            category=payload.category,
            external_reviewer_id=payload.reviewer_id,
            verified_purchase=payload.verified_purchase,
            dataset_source="manual_analysis",
            is_sample=False,
            run_lime=True,
        )
        db.commit()
        db.refresh(review)
        return get_review_detail(review.id, db)

    # Ephemeral scoring without saving
    recent_rows = db.query(Review.id, Review.review_text).order_by(Review.id.desc()).limit(300).all()
    sims = find_similar_reviews_for_target(
        target_review_id=-1,
        target_text=payload.review_text,
        candidate_reviews=[(row.id, row.review_text) for row in recent_rows],
        threshold=get_settings().SIMILARITY_THRESHOLD,
    )
    result = predictor.analyze_review(
        review_text=payload.review_text,
        rating=payload.rating,
        verified_purchase=payload.verified_purchase,
        similarity_matches=sims,
        run_lime=True,
    )
    return result


@router.post("/reviews/bulk-preview")
async def preview_csv_upload(file: UploadFile = File(...)):
    """Inspect uploaded CSV headers, missing values, and first 5 rows before ingestion."""
    settings = get_settings()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only .csv files are supported.")

    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB free-tier upload limit.",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        df = pd.read_csv(tmp_path, nrows=500, dtype=str, keep_default_na=False)
        columns = [str(c).strip() for c in df.columns]
        missing_summary = {col: int((df[col].str.strip() == "").sum()) for col in columns}
        preview_rows = df.head(5).to_dict(orient="records")
        return {
            "filename": file.filename,
            "detected_columns": columns,
            "sampled_row_count": int(len(df)),
            "missing_value_counts": missing_summary,
            "preview_rows": preview_rows,
        }
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid CSV format: {str(exc)}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post("/reviews/bulk-upload")
async def bulk_upload_csv(
    file: UploadFile = File(...),
    dataset_name: str = Form(default="uploaded_csv"),
    column_mapping: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    """Validate and process an uploaded CSV file in memory-safe chunks, saving results to DB."""
    settings = get_settings()
    predictor = get_predictor()
    if not predictor.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained ML model is unavailable. Cannot score batch upload.",
        )

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only .csv files are supported.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV file is empty.")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB upload limit.",
        )

    mapping_dict: Dict[str, str] = {}
    if column_mapping:
        try:
            mapping_dict = json.loads(column_mapping)
        except json.JSONDecodeError:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid column_mapping JSON.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        batch = process_csv_upload_in_chunks(
            db=db,
            file_path=tmp_path,
            filename=file.filename,
            dataset_name=dataset_name,
            column_mapping=mapping_dict,
            chunk_size=100,
        )
        return {
            "batch_id": batch.id,
            "filename": batch.filename,
            "dataset_name": batch.dataset_name,
            "total_rows": batch.total_rows,
            "processed_rows": batch.processed_rows,
            "failed_rows": batch.failed_rows,
            "duplicate_rows": batch.duplicate_rows,
            "suspicious_count": batch.suspicious_count,
            "status": batch.status,
            "error_details": batch.error_details or [],
            "created_at": batch.created_at.isoformat(),
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.get("/batches")
def list_batches(db: Session = Depends(get_db)):
    batches = db.query(Batch).order_by(Batch.created_at.desc()).limit(50).all()
    return [
        {
            "batch_id": b.id,
            "filename": b.filename,
            "dataset_name": b.dataset_name,
            "total_rows": b.total_rows,
            "processed_rows": b.processed_rows,
            "failed_rows": b.failed_rows,
            "duplicate_rows": b.duplicate_rows,
            "suspicious_count": b.suspicious_count,
            "status": b.status,
            "created_at": b.created_at.isoformat(),
        }
        for b in batches
    ]


@router.get("/batches/{batch_id}")
def get_batch_detail(batch_id: int, db: Session = Depends(get_db)):
    b = db.query(Batch).filter(Batch.id == batch_id).first()
    if not b:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found.")
    return {
        "batch_id": b.id,
        "filename": b.filename,
        "dataset_name": b.dataset_name,
        "total_rows": b.total_rows,
        "processed_rows": b.processed_rows,
        "failed_rows": b.failed_rows,
        "duplicate_rows": b.duplicate_rows,
        "suspicious_count": b.suspicious_count,
        "status": b.status,
        "error_details": b.error_details or [],
        "created_at": b.created_at.isoformat(),
    }
