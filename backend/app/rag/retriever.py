"""Lightweight TF-IDF RAG retriever over PostgreSQL review, product, and investigation records."""

from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session, joinedload

from app.models.entities import Batch, Investigation, Product, Review, Reviewer


def retrieve_database_context(db: Session, query: str, top_k: int = 6) -> Dict[str, Any]:
    """
    Retrieve relevant reviews, products, reviewers, investigations, and dataset stats
    strictly from PostgreSQL using lightweight TF-IDF cosine matching.
    """
    total_reviews = db.query(Review).count()
    suspicious_reviews = db.query(Review).filter(Review.prediction == "Suspicious").count()
    high_risk_reviews = db.query(Review).filter(Review.risk_score >= 60).count()
    avg_risk = 0.0
    if total_reviews > 0:
        scores = [r[0] for r in db.query(Review.risk_score).all()]
        avg_risk = round(sum(scores) / len(scores), 2)

    products = db.query(Product).order_by(Product.suspicious_review_count.desc()).all()
    product_stats = [
        {
            "product_id": p.external_product_id,
            "product_name": p.product_name,
            "category": p.category,
            "total_reviews": p.total_reviews,
            "average_rating": p.average_rating,
            "suspicious_review_count": p.suspicious_review_count,
            "suspicious_proportion": round(p.suspicious_review_count / max(1, p.total_reviews), 3),
        }
        for p in products[:10]
    ]

    reviewers = db.query(Reviewer).order_by(Reviewer.suspicious_review_count.desc()).all()
    reviewer_stats = [
        {
            "reviewer_id": rv.external_reviewer_id,
            "total_reviews": rv.total_reviews,
            "average_rating": rv.average_rating,
            "suspicious_review_count": rv.suspicious_review_count,
            "timing_pattern": (rv.behaviour_features or {}).get("timing_pattern"),
        }
        for rv in reviewers[:10]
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

    # Build TF-IDF corpus over up to 250 recent reviews + investigation notes
    reviews = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .order_by(Review.id.desc())
        .limit(250)
        .all()
    )

    retrieved_reviews: List[Dict[str, Any]] = []
    if reviews:
        docs = [
            f"{r.external_review_id} {r.product.product_name if r.product else ''} "
            f"{r.reviewer.external_reviewer_id if r.reviewer else ''} "
            f"{r.prediction} {r.sentiment} {r.review_text} {r.explanation_summary or ''}"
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
                    "product_name": r.product.product_name if r.product else "Unknown",
                    "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else "Unknown",
                    "rating": r.rating,
                    "sentiment": r.sentiment,
                    "prediction": r.prediction,
                    "risk_score": r.risk_score,
                    "review_text": r.review_text[:280],
                    "explanation_summary": r.explanation_summary,
                }
            )

    return {
        "dataset_summary": {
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
