"""Dashboard summary and trend endpoints backed strictly by PostgreSQL/SQLite records."""

from collections import defaultdict
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.database.session import get_db
from app.models.entities import Investigation, Review

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


def _apply_filters(
    reviews: list[Review],
    category: Optional[str],
    risk_band: Optional[str],
    dataset_source: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
) -> list[Review]:
    settings = get_settings()
    filtered = []
    for r in reviews:
        if category and (not r.product or r.product.category != category):
            continue
        if dataset_source and r.dataset_source != dataset_source:
            continue
        if date_from and r.review_date.strftime("%Y-%m-%d") < date_from:
            continue
        if date_to and r.review_date.strftime("%Y-%m-%d") > date_to:
            continue
        if risk_band:
            s = r.risk_score
            if risk_band == "low" and s >= settings.RISK_LOW_THRESHOLD:
                continue
            if risk_band == "moderate" and not (settings.RISK_LOW_THRESHOLD <= s < settings.RISK_MODERATE_THRESHOLD):
                continue
            if risk_band == "high" and not (settings.RISK_MODERATE_THRESHOLD <= s < settings.RISK_HIGH_THRESHOLD):
                continue
            if risk_band == "very_high" and s < settings.RISK_HIGH_THRESHOLD:
                continue
        filtered.append(r)
    return filtered


@router.get("/summary")
def get_dashboard_summary(
    category: Optional[str] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    dataset_source: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Aggregate KPIs, distributions, recent suspicious reviews, and investigation activity."""
    settings = get_settings()
    all_reviews = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .order_by(Review.review_date.desc())
        .all()
    )
    all_sources = sorted({r.dataset_source for r in all_reviews})
    all_categories = sorted({r.product.category for r in all_reviews if r.product})

    reviews = _apply_filters(all_reviews, category, risk_band, dataset_source, date_from, date_to)
    total = len(reviews)
    suspicious = sum(1 for r in reviews if r.prediction == "Suspicious")
    likely_genuine = total - suspicious
    high_risk = sum(1 for r in reviews if r.risk_score >= settings.RISK_MODERATE_THRESHOLD)
    avg_risk = round(sum(r.risk_score for r in reviews) / total, 1) if total else 0.0
    detection_rate = round((suspicious / total) * 100.0, 1) if total else 0.0

    sentiment_counts = defaultdict(int)
    risk_buckets = {"0-29 Low": 0, "30-59 Moderate": 0, "60-79 High": 0, "80-100 Very High": 0}
    category_stats = defaultdict(lambda: {"category": "", "total": 0, "suspicious": 0, "genuine": 0, "risk_sum": 0.0})

    for r in reviews:
        sentiment_counts[r.sentiment] += 1
        if r.risk_score < settings.RISK_LOW_THRESHOLD:
            risk_buckets["0-29 Low"] += 1
        elif r.risk_score < settings.RISK_MODERATE_THRESHOLD:
            risk_buckets["30-59 Moderate"] += 1
        elif r.risk_score < settings.RISK_HIGH_THRESHOLD:
            risk_buckets["60-79 High"] += 1
        else:
            risk_buckets["80-100 Very High"] += 1

        cat = r.product.category if r.product else "General"
        cs = category_stats[cat]
        cs["category"] = cat
        cs["total"] += 1
        cs["risk_sum"] += r.risk_score
        if r.prediction == "Suspicious":
            cs["suspicious"] += 1
        else:
            cs["genuine"] += 1

    recent_suspicious = [
        {
            "id": r.id,
            "external_review_id": r.external_review_id,
            "product_name": r.product.product_name if r.product else "Unknown",
            "category": r.product.category if r.product else "General",
            "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else "Anonymous",
            "rating": r.rating,
            "sentiment": r.sentiment,
            "risk_score": r.risk_score,
            "prediction": r.prediction,
            "review_date": r.review_date.isoformat(),
            "review_text": r.review_text[:160],
            "is_sample": r.is_sample,
        }
        for r in sorted(
            [rv for rv in reviews if rv.prediction == "Suspicious" or rv.risk_score >= 60],
            key=lambda x: (x.risk_score, x.review_date),
            reverse=True,
        )[:6]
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

    is_only_sample = total > 0 and all(r.is_sample for r in reviews)

    return {
        "is_sample_only": is_only_sample,
        "available_sources": all_sources,
        "available_categories": all_categories,
        "kpis": {
            "total_reviews": total,
            "likely_genuine_reviews": likely_genuine,
            "suspicious_reviews": suspicious,
            "high_risk_reviews": high_risk,
            "average_risk_score": avg_risk,
            "detection_rate": detection_rate,
        },
        "class_distribution": [
            {"name": "Likely Genuine", "value": likely_genuine},
            {"name": "Suspicious", "value": suspicious},
        ],
        "sentiment_distribution": [
            {"sentiment": k, "count": sentiment_counts.get(k, 0)}
            for k in ["Positive", "Neutral", "Negative"]
        ],
        "risk_distribution": [
            {"bucket": k, "count": v} for k, v in risk_buckets.items()
        ],
        "category_analysis": [
            {
                "category": v["category"],
                "total": v["total"],
                "suspicious": v["suspicious"],
                "genuine": v["genuine"],
                "avg_risk": round(v["risk_sum"] / max(1, v["total"]), 1),
            }
            for v in sorted(category_stats.values(), key=lambda x: x["total"], reverse=True)
        ],
        "recent_suspicious_reviews": recent_suspicious,
        "recent_investigations": recent_investigations,
    }


@router.get("/trends")
def get_dashboard_trends(
    category: Optional[str] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    dataset_source: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Return daily review volume, suspicious activity, and sentiment trends."""
    all_reviews = (
        db.query(Review)
        .options(joinedload(Review.product))
        .order_by(Review.review_date.asc())
        .all()
    )
    reviews = _apply_filters(all_reviews, category, risk_band, dataset_source, date_from, date_to)

    by_day = defaultdict(
        lambda: {"date": "", "total": 0, "suspicious": 0, "genuine": 0, "risk_sum": 0.0, "positive": 0, "neutral": 0, "negative": 0}
    )
    for r in reviews:
        d = r.review_date.strftime("%Y-%m-%d")
        bucket = by_day[d]
        bucket["date"] = d
        bucket["total"] += 1
        bucket["risk_sum"] += r.risk_score
        if r.prediction == "Suspicious":
            bucket["suspicious"] += 1
        else:
            bucket["genuine"] += 1
        if r.sentiment == "Positive":
            bucket["positive"] += 1
        elif r.sentiment == "Negative":
            bucket["negative"] += 1
        else:
            bucket["neutral"] += 1

    return [
        {
            "date": vals["date"],
            "total": vals["total"],
            "suspicious": vals["suspicious"],
            "genuine": vals["genuine"],
            "avg_risk_score": round(vals["risk_sum"] / max(1, vals["total"]), 1),
            "positive": vals["positive"],
            "neutral": vals["neutral"],
            "negative": vals["negative"],
        }
        for _, vals in sorted(by_day.items())
    ]
