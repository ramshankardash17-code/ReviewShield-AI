"""SQL-aggregated TF-IDF RAG retriever over PostgreSQL review, category, and investigation records."""

from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import case, func
from sqlalchemy.orm import Session, joinedload

from app.models.entities import Batch, Dataset, Investigation, Review, Reviewer


def retrieve_database_context(db: Session, query: str, top_k: int = 6) -> Dict[str, Any]:
    """
    Retrieve aggregated dataset metrics and top-k TF-IDF matching reviews
    using SQL aggregations so 40,000+ rows remain fast on Render free tier.
    """
    ds = db.query(Dataset).order_by(Dataset.is_sample.asc(), Dataset.id.desc()).first()
    ds_filter = [Review.dataset_id == ds.id] if ds else []

    agg = (
        db.query(
            func.count(Review.id).label("total"),
            func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).label("suspicious"),
            func.sum(case((Review.risk_score >= 60, 1), else_=0)).label("high_risk"),
            func.avg(Review.risk_score).label("avg_risk"),
        )
        .filter(*ds_filter)
        .one()
    )
    total_reviews = int(agg.total or 0)
    suspicious_reviews = int(agg.suspicious or 0)
    high_risk_reviews = int(agg.high_risk or 0)
    avg_risk = round(float(agg.avg_risk or 0.0), 2)

    cat_rows = (
        db.query(
            Review.product_category,
            func.count(Review.id).label("total"),
            func.avg(Review.rating).label("avg_rating"),
            func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).label("susp_cnt"),
        )
        .filter(*ds_filter)
        .group_by(Review.product_category)
        .order_by(func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).desc())
        .limit(10)
        .all()
    )
    product_stats = [
        {
            "product_id": row.product_category,
            "product_name": row.product_category,
            "category": row.product_category,
            "total_reviews": int(row.total or 0),
            "average_rating": round(float(row.avg_rating or 0.0), 2),
            "suspicious_review_count": int(row.susp_cnt or 0),
            "suspicious_proportion": round(int(row.susp_cnt or 0) / max(1, int(row.total or 0)), 3),
        }
        for row in cat_rows
    ]

    reviewers = db.query(Reviewer).order_by(Reviewer.suspicious_review_count.desc()).limit(10).all()
    reviewer_stats = [
        {
            "reviewer_id": rv.external_reviewer_id,
            "total_reviews": rv.total_reviews,
            "average_rating": rv.average_rating,
            "suspicious_review_count": rv.suspicious_review_count,
            "timing_pattern": (rv.behaviour_features or {}).get("timing_pattern"),
        }
        for rv in reviewers
    ]

    investigations = (
        db.query(Investigation)
        .options(joinedload(Investigation.notes))
        .order_by(Investigation.updated_at.desc())
        .limit(8)
        .all()
    )
    inv_summaries = [
        {
            "id": inv.id,
            "title": inv.title,
            "status": inv.status,
            "priority": inv.priority,
            "human_decision": inv.human_decision,
            "notes": [n.note for n in inv.notes[:3]],
        }
        for inv in investigations
    ]

    batches = db.query(Batch).order_by(Batch.created_at.desc()).limit(5).all()
    batch_summaries = [
        {
            "id": b.id,
            "filename": b.filename,
            "dataset_name": b.dataset_name,
            "processed_rows": b.processed_rows,
            "failed_rows": b.failed_rows,
            "suspicious_count": b.suspicious_count,
            "status": b.status,
        }
        for b in batches
    ]

    # Sample top high-risk + top genuine reviews (bounded 250 rows) for TF-IDF RAG retrieval
    reviews = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .filter(*ds_filter)
        .order_by(Review.risk_score.desc(), Review.id.desc())
        .limit(250)
        .all()
    )

    retrieved_reviews: List[Dict[str, Any]] = []
    if reviews:
        docs = [
            f"{r.external_review_id} {r.product_category} {r.original_label or ''} "
            f"{r.prediction} {r.sentiment} {r.review_text}"
            for r in reviews
        ]
        try:
            vec = TfidfVectorizer(max_features=2000, stop_words="english")
            mat = vec.fit_transform(docs + [query])
            sims = cosine_similarity(mat[-1:], mat[:-1]).flatten()
            ranked_idx = sorted(range(len(reviews)), key=lambda i: (sims[i], reviews[i].risk_score), reverse=True)[:top_k]
        except ValueError:
            ranked_idx = list(range(min(top_k, len(reviews))))

        for idx in ranked_idx:
            r = reviews[idx]
            retrieved_reviews.append(
                {
                    "id": r.id,
                    "external_review_id": r.external_review_id,
                    "product_name": r.product.product_name if r.product else r.product_category,
                    "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else "N/A",
                    "rating": r.rating,
                    "sentiment": r.sentiment,
                    "original_label": r.original_label,
                    "prediction": r.prediction,
                    "risk_score": r.risk_score,
                    "review_text": r.review_text[:280],
                    "explanation_summary": r.explanation_summary,
                }
            )

    return {
        "dataset_summary": {
            "dataset_name": ds.name if ds else "None",
            "total_reviews": total_reviews,
            "suspicious_reviews": suspicious_reviews,
            "likely_genuine_reviews": total_reviews - suspicious_reviews,
            "high_risk_reviews": high_risk_reviews,
            "average_risk_score": avg_risk,
        },
        "top_products": product_stats,
        "top_reviewers": reviewer_stats,
        "recent_investigations": inv_summaries,
        "recent_batches": batch_summaries,
        "retrieved_reviews": retrieved_reviews,
    }
