"""SQL-aggregated dashboard summary and trend endpoints backed by PostgreSQL."""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, func
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.database.session import get_db
from app.models.entities import Dataset, Investigation, ModelRun, Review

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


def _build_filters(
    dataset_id: Optional[int],
    category: Optional[str],
    risk_band: Optional[str],
):
    settings = get_settings()
    clauses = []
    if dataset_id is not None:
        clauses.append(Review.dataset_id == dataset_id)
    if category:
        clauses.append(Review.product_category == category)
    if risk_band == "low":
        clauses.append(Review.risk_score < settings.RISK_LOW_THRESHOLD)
    elif risk_band == "moderate":
        clauses.append(Review.risk_score >= settings.RISK_LOW_THRESHOLD)
        clauses.append(Review.risk_score < settings.RISK_MODERATE_THRESHOLD)
    elif risk_band == "high":
        clauses.append(Review.risk_score >= settings.RISK_MODERATE_THRESHOLD)
        clauses.append(Review.risk_score < settings.RISK_HIGH_THRESHOLD)
    elif risk_band == "very_high":
        clauses.append(Review.risk_score >= settings.RISK_HIGH_THRESHOLD)
    return clauses


@router.get("/summary")
def get_dashboard_summary(
    dataset_id: Optional[int] = Query(default=None),
    category: Optional[str] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Aggregate all dashboard KPIs, distributions, model metrics, and examples via SQL."""
    settings = get_settings()

    datasets = db.query(Dataset).order_by(Dataset.id.desc()).all()
    selected_ds = None
    if dataset_id is not None:
        selected_ds = next((d for d in datasets if d.id == dataset_id), None)
    elif datasets:
        # Default to newest non-sample dataset if available, otherwise newest dataset
        selected_ds = next((d for d in datasets if not d.is_sample), datasets[0])
        dataset_id = selected_ds.id

    clauses = _build_filters(dataset_id, category, risk_band)

    agg = (
        db.query(
            func.count(Review.id).label("total"),
            func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).label("suspicious"),
            func.sum(case((Review.risk_score >= settings.RISK_MODERATE_THRESHOLD, 1), else_=0)).label("high_risk"),
            func.sum(case((Review.is_duplicate.is_(True), 1), else_=0)).label("duplicates"),
            func.avg(Review.risk_score).label("avg_risk"),
        )
        .filter(*clauses)
        .one()
    )

    total = int(agg.total or 0)
    suspicious = int(agg.suspicious or 0)
    likely_genuine = total - suspicious
    high_risk = int(agg.high_risk or 0)
    duplicate_count = int(agg.duplicates or 0)
    avg_risk = round(float(agg.avg_risk or 0.0), 1)
    detection_rate = round((suspicious / total) * 100.0, 1) if total else 0.0

    # Original label distribution (CG vs OR)
    orig_rows = (
        db.query(Review.original_label, func.count(Review.id))
        .filter(*clauses, Review.original_label.isnot(None))
        .group_by(Review.original_label)
        .all()
    )
    lbl_map = (selected_ds.label_mapping if selected_ds and selected_ds.label_mapping else None) or settings.label_mapping_dict
    original_label_distribution = [
        {
            "raw_label": lbl,
            "label": f"{lbl} ({lbl_map.get(lbl, lbl)})",
            "count": int(cnt),
        }
        for lbl, cnt in sorted(orig_rows, key=lambda x: x[0] or "")
    ]

    # Ratings distribution (1 to 5)
    rating_rows = (
        db.query(Review.rating, func.count(Review.id))
        .filter(*clauses)
        .group_by(Review.rating)
        .order_by(Review.rating.asc())
        .all()
    )
    rating_distribution = [
        {"rating": f"{float(rt):.0f} ★", "numeric_rating": float(rt), "count": int(cnt)}
        for rt, cnt in rating_rows
    ]

    # Sentiment distribution
    sent_rows = (
        db.query(Review.sentiment, func.count(Review.id))
        .filter(*clauses)
        .group_by(Review.sentiment)
        .all()
    )
    sent_dict = {s: int(c) for s, c in sent_rows}
    sentiment_distribution = [
        {"sentiment": k, "count": sent_dict.get(k, 0)}
        for k in ["Positive", "Neutral", "Negative"]
    ]

    # Risk score distribution
    risk_agg = (
        db.query(
            func.sum(case((Review.risk_score < settings.RISK_LOW_THRESHOLD, 1), else_=0)).label("low"),
            func.sum(
                case(
                    ((Review.risk_score >= settings.RISK_LOW_THRESHOLD) & (Review.risk_score < settings.RISK_MODERATE_THRESHOLD), 1),
                    else_=0,
                )
            ).label("mod"),
            func.sum(
                case(
                    ((Review.risk_score >= settings.RISK_MODERATE_THRESHOLD) & (Review.risk_score < settings.RISK_HIGH_THRESHOLD), 1),
                    else_=0,
                )
            ).label("high"),
            func.sum(case((Review.risk_score >= settings.RISK_HIGH_THRESHOLD, 1), else_=0)).label("vhigh"),
        )
        .filter(*clauses)
        .one()
    )
    risk_distribution = [
        {"bucket": "0-29 Low", "count": int(risk_agg.low or 0)},
        {"bucket": "30-59 Moderate", "count": int(risk_agg.mod or 0)},
        {"bucket": "60-79 High", "count": int(risk_agg.high or 0)},
        {"bucket": "80-100 Very High", "count": int(risk_agg.vhigh or 0)},
    ]

    # Category distribution (actual product_category + CG/OR/Predicted counts)
    cat_rows = (
        db.query(
            Review.product_category,
            func.count(Review.id).label("total"),
            func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).label("suspicious"),
            func.sum(case((Review.original_label == "CG", 1), else_=0)).label("cg_count"),
            func.sum(case((Review.original_label == "OR", 1), else_=0)).label("or_count"),
            func.avg(Review.risk_score).label("avg_risk"),
        )
        .filter(*clauses)
        .group_by(Review.product_category)
        .order_by(func.count(Review.id).desc())
        .all()
    )
    category_analysis = [
        {
            "category": row.product_category,
            "total": int(row.total or 0),
            "suspicious": int(row.suspicious or 0),
            "genuine": int(row.total or 0) - int(row.suspicious or 0),
            "cg_count": int(row.cg_count or 0),
            "or_count": int(row.or_count or 0),
            "avg_risk": round(float(row.avg_risk or 0.0), 1),
        }
        for row in cat_rows
    ]

    all_categories = [
        row[0]
        for row in db.query(Review.product_category)
        .filter(*([Review.dataset_id == dataset_id] if dataset_id is not None else []))
        .distinct()
        .order_by(Review.product_category.asc())
        .all()
    ]

    # Suspicious review examples
    suspicious_rows = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .filter(*clauses, (Review.prediction == "Suspicious") | (Review.original_label == "CG"))
        .order_by(Review.risk_score.desc(), Review.id.asc())
        .limit(8)
        .all()
    )
    recent_suspicious = [
        {
            "id": r.id,
            "external_review_id": r.external_review_id,
            "product_name": r.product.product_name if r.product else r.product_category,
            "category": r.product_category,
            "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else None,
            "rating": r.rating,
            "sentiment": r.sentiment,
            "original_label": r.original_label,
            "risk_score": r.risk_score,
            "prediction": r.prediction,
            "review_date": r.review_date.isoformat() if r.review_date else None,
            "review_text": r.review_text[:180],
            "is_sample": r.is_sample,
        }
        for r in suspicious_rows
    ]

    recent_investigations = [
        {
            "id": inv.id,
            "title": inv.title,
            "status": inv.status,
            "priority": inv.priority,
            "updated_at": inv.updated_at.isoformat(),
        }
        for inv in db.query(Investigation).order_by(Investigation.updated_at.desc()).limit(5).all()
    ]

    # Selected model metrics + confusion matrix from model_runs
    selected_run = db.query(ModelRun).filter(ModelRun.is_selected.is_(True)).order_by(ModelRun.created_at.desc()).first()
    all_runs = db.query(ModelRun).order_by(ModelRun.is_selected.desc(), ModelRun.id.asc()).all()

    return {
        "is_sample_only": bool(selected_ds.is_sample) if selected_ds else False,
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "source_filename": d.source_filename,
                "total_records": d.total_records,
                "duplicate_count": d.duplicate_count,
                "has_reviewer_ids": d.has_reviewer_ids,
                "has_product_ids": d.has_product_ids,
                "has_timestamps": d.has_timestamps,
                "has_original_labels": d.has_original_labels,
                "is_sample": d.is_sample,
            }
            for d in datasets
        ],
        "active_dataset": (
            {
                "id": selected_ds.id,
                "name": selected_ds.name,
                "source_filename": selected_ds.source_filename,
                "total_records": selected_ds.total_records,
                "duplicate_count": selected_ds.duplicate_count,
                "has_reviewer_ids": selected_ds.has_reviewer_ids,
                "has_product_ids": selected_ds.has_product_ids,
                "has_timestamps": selected_ds.has_timestamps,
                "has_verified_purchase": selected_ds.has_verified_purchase,
                "has_original_labels": selected_ds.has_original_labels,
                "label_mapping": selected_ds.label_mapping,
                "is_sample": selected_ds.is_sample,
            }
            if selected_ds
            else None
        ),
        "available_categories": all_categories,
        "kpis": {
            "total_reviews": total,
            "likely_genuine_reviews": likely_genuine,
            "suspicious_reviews": suspicious,
            "high_risk_reviews": high_risk,
            "duplicate_reviews": duplicate_count,
            "average_risk_score": avg_risk,
            "detection_rate": detection_rate,
        },
        "class_distribution": [
            {"name": "Likely Genuine", "value": likely_genuine},
            {"name": "Suspicious", "value": suspicious},
        ],
        "original_label_distribution": original_label_distribution,
        "rating_distribution": rating_distribution,
        "sentiment_distribution": sentiment_distribution,
        "risk_distribution": risk_distribution,
        "category_analysis": category_analysis,
        "recent_suspicious_reviews": recent_suspicious,
        "recent_investigations": recent_investigations,
        "model_performance": (
            {
                "selected_model": selected_run.model_name,
                "model_version": selected_run.model_version,
                "dataset_name": selected_run.dataset_name,
                "metrics": selected_run.evaluation_metrics,
                "all_models": [
                    {
                        "model_name": r.model_name,
                        "is_selected": r.is_selected,
                        "accuracy": r.evaluation_metrics.get("accuracy"),
                        "precision": r.evaluation_metrics.get("precision"),
                        "recall": r.evaluation_metrics.get("recall"),
                        "f1": r.evaluation_metrics.get("f1"),
                        "roc_auc": r.evaluation_metrics.get("roc_auc"),
                        "pr_auc": r.evaluation_metrics.get("pr_auc"),
                        "cv_f1_mean": r.evaluation_metrics.get("cv_f1_mean"),
                    }
                    for r in all_runs
                ],
            }
            if selected_run
            else None
        ),
    }


@router.get("/trends")
def get_dashboard_trends(
    dataset_id: Optional[int] = Query(default=None),
    category: Optional[str] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """
    Return date-based trends ONLY when reviews in the selected dataset actually contain timestamps.
    Never fabricates timestamps when review_date is null.
    """
    if dataset_id is None:
        ds = db.query(Dataset).order_by(Dataset.is_sample.asc(), Dataset.id.desc()).first()
        dataset_id = ds.id if ds else None

    clauses = _build_filters(dataset_id, category, risk_band)
    timestamped_count = db.query(func.count(Review.id)).filter(*clauses, Review.review_date.isnot(None)).scalar() or 0
    if timestamped_count == 0:
        return {
            "available": False,
            "reason": "The selected dataset does not contain a review_date/timestamp column, so time-series trends cannot be computed without fabricating dates.",
            "required_columns": ["review_date"],
            "points": [],
        }

    day_expr = func.date(Review.review_date)
    rows = (
        db.query(
            day_expr.label("day"),
            func.count(Review.id).label("total"),
            func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).label("suspicious"),
            func.avg(Review.risk_score).label("avg_risk"),
        )
        .filter(*clauses, Review.review_date.isnot(None))
        .group_by(day_expr)
        .order_by(day_expr.asc())
        .all()
    )
    return {
        "available": True,
        "reason": None,
        "required_columns": [],
        "points": [
            {
                "date": str(row.day),
                "total": int(row.total or 0),
                "suspicious": int(row.suspicious or 0),
                "genuine": int(row.total or 0) - int(row.suspicious or 0),
                "avg_risk_score": round(float(row.avg_risk or 0.0), 1),
            }
            for row in rows
        ],
    }
