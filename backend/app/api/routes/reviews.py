"""Reviews explorer, single-review ML analysis, chunked CSV bulk upload, and batches endpoints."""

import json
import os
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
import pandas as pd
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.database.session import get_db
from app.ml.prediction import get_predictor
from app.ml.similarity import find_similar_reviews_for_target
from app.models.entities import Batch, Dataset, InvestigationReview, Review, ReviewSimilarity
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
        "dataset_id": r.dataset_id,
        "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else None,
        "product_id": r.product.external_product_id if r.product else None,
        "product_name": r.product.product_name if r.product else r.product_category,
        "category": r.product_category,
        "review_text": r.review_text,
        "rating": r.rating,
        "review_date": r.review_date.isoformat() if r.review_date else None,
        "verified_purchase": r.verified_purchase,
        "helpful_votes": r.helpful_votes,
        "sentiment": r.sentiment,
        "sentiment_score": r.sentiment_score,
        "original_label": r.original_label,
        "prediction": r.prediction,
        "risk_score": r.risk_score,
        "model_probability": r.model_probability,
        "model_version": r.model_version,
        "explanation_summary": r.explanation_summary,
        "investigation_status": _review_investigation_status(r),
        "is_duplicate": r.is_duplicate,
        "duplicate_group_id": r.duplicate_group_id,
        "dataset_source": r.dataset_source,
        "is_sample": r.is_sample,
    }


def _build_review_query(
    db: Session,
    dataset_id: Optional[int],
    search: Optional[str],
    prediction: Optional[str],
    original_label: Optional[str],
    sentiment: Optional[str],
    category: Optional[str],
    risk_min: Optional[float],
    risk_max: Optional[float],
    sort_by: str,
    sort_dir: str,
):
    query = db.query(Review).options(
        joinedload(Review.product),
        joinedload(Review.reviewer),
        joinedload(Review.investigation_links).joinedload(InvestigationReview.investigation),
    )

    if dataset_id is not None:
        query = query.filter(Review.dataset_id == dataset_id)
    if prediction:
        query = query.filter(Review.prediction == prediction)
    if original_label:
        query = query.filter(Review.original_label == original_label.upper())
    if sentiment:
        query = query.filter(Review.sentiment == sentiment)
    if category:
        query = query.filter(Review.product_category == category)
    if risk_min is not None:
        query = query.filter(Review.risk_score >= risk_min)
    if risk_max is not None:
        query = query.filter(Review.risk_score <= risk_max)
    if search:
        pat = f"%{search.strip()}%"
        query = query.filter(Review.review_text.ilike(pat) | Review.external_review_id.ilike(pat))

    sort_col_map = {
        "risk_score": Review.risk_score,
        "rating": Review.rating,
        "review_date": Review.review_date,
        "sentiment_score": Review.sentiment_score,
        "id": Review.id,
    }
    col = sort_col_map.get(sort_by, Review.id)
    order_fn = desc if sort_dir.lower() == "desc" else asc
    return query.order_by(order_fn(col), desc(Review.id))


@router.get("/reviews")
def list_reviews(
    dataset_id: Optional[int] = Query(default=None),
    search: Optional[str] = Query(default=None),
    prediction: Optional[str] = Query(default=None),
    original_label: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    risk_min: Optional[float] = Query(default=None, ge=0, le=100),
    risk_max: Optional[float] = Query(default=None, ge=0, le=100),
    sort_by: str = Query(default="risk_score"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """SQL-paginated review explorer supporting 40,000+ rows cleanly."""
    query = _build_review_query(
        db, dataset_id, search, prediction, original_label, sentiment, category, risk_min, risk_max, sort_by, sort_dir
    )
    total = query.order_by(None).count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": [_serialize_review_row(r) for r in rows],
    }


@router.get("/reviews/export")
def export_reviews_csv(
    dataset_id: Optional[int] = Query(default=None),
    search: Optional[str] = Query(default=None),
    prediction: Optional[str] = Query(default=None),
    original_label: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    risk_min: Optional[float] = Query(default=None, ge=0, le=100),
    risk_max: Optional[float] = Query(default=None, ge=0, le=100),
    limit: int = Query(default=5000, ge=1, le=50000),
    db: Session = Depends(get_db),
):
    """Export filtered reviews (with original_label & predicted label) as CSV."""
    query = _build_review_query(
        db, dataset_id, search, prediction, original_label, sentiment, category, risk_min, risk_max, "risk_score", "desc"
    )
    rows = query.limit(limit).all()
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

    # Also surface duplicate group members if is_duplicate / duplicate_group_id is set
    if not similarity_matches and r.duplicate_group_id:
        dup_peers = (
            db.query(Review)
            .filter(Review.duplicate_group_id == r.duplicate_group_id, Review.id != r.id)
            .limit(5)
            .all()
        )
        for peer in dup_peers:
            similarity_matches.append(
                {
                    "similar_review_id": peer.id,
                    "external_review_id": peer.external_review_id,
                    "similarity_score": 1.0,
                    "method": "normalized_text_match",
                    "excerpt": peer.review_text[:180],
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
    """Analyse an individual review using review_text, rating, and product_category."""
    predictor = get_predictor()
    if not predictor.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained ML model is unavailable. Run scripts/train_models.py to generate model artifacts.",
        )

    if payload.save_to_db:
        ds = db.query(Dataset).filter(Dataset.name == "manual_submissions").first()
        if not ds:
            ds = Dataset(
                name="manual_submissions",
                source_filename="interactive_analysis",
                has_reviewer_ids=bool(payload.reviewer_id),
                has_product_ids=bool(payload.product_id),
                has_timestamps=False,
                has_verified_purchase=payload.verified_purchase is not None,
                has_original_labels=False,
                is_sample=False,
            )
            db.add(ds)
            db.flush()

        review = analyze_and_persist_review(
            db=db,
            review_text=payload.review_text,
            rating=payload.rating,
            product_category=payload.product_category,
            external_product_id=payload.product_id,
            product_name=payload.product_name,
            external_reviewer_id=payload.reviewer_id,
            verified_purchase=payload.verified_purchase,
            dataset_id=ds.id,
            dataset_source="manual_submissions",
            is_sample=False,
            run_lime=True,
        )
        ds.total_records = db.query(Review).filter(Review.dataset_id == ds.id).count()
        db.commit()
        db.refresh(review)
        return get_review_detail(review.id, db)

    recent_rows = db.query(Review.id, Review.review_text).order_by(Review.id.desc()).limit(250).all()
    sims = find_similar_reviews_for_target(
        target_review_id=-1,
        target_text=payload.review_text,
        candidate_reviews=[(row.id, row.review_text) for row in recent_rows],
        threshold=get_settings().SIMILARITY_THRESHOLD,
    )
    return predictor.analyze_review(
        review_text=payload.review_text,
        rating=payload.rating,
        product_category=payload.product_category,
        verified_purchase=bool(payload.verified_purchase) if payload.verified_purchase is not None else False,
        similarity_matches=sims,
        run_lime=True,
    )


@router.post("/reviews/bulk-preview")
async def preview_csv_upload(file: UploadFile = File(...)):
    """Inspect uploaded CSV headers, missing values, and sample rows before ingestion."""
    settings = get_settings()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only .csv files are supported.")

    content = await file.read()
    if len(content) > settings.max_upload_bytes * 2:  # Allow up to 20 MB for the full 15.3 MB CSV
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds 20 MB upload limit.",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        df = pd.read_csv(tmp_path, nrows=1000, dtype=str, keep_default_na=False)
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
    label_mapping: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    """Validate and process an uploaded CSV file in chunks, saving records & predictions to PostgreSQL."""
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
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds 20 MB upload limit.",
        )

    mapping_dict: Dict[str, str] = {}
    if column_mapping:
        try:
            mapping_dict = json.loads(column_mapping)
        except json.JSONDecodeError:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid column_mapping JSON.")

    lbl_map_dict: Optional[Dict[str, str]] = None
    if label_mapping:
        try:
            lbl_map_dict = json.loads(label_mapping)
        except json.JSONDecodeError:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid label_mapping JSON.")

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
            label_mapping=lbl_map_dict,
            chunk_size=1000,
        )
        return {
            "batch_id": batch.id,
            "dataset_id": batch.dataset_id,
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
            "dataset_id": b.dataset_id,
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
        "dataset_id": b.dataset_id,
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
