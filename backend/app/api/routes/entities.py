"""Reviewer behaviour and product analytics endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload

from app.database.session import get_db
from app.models.entities import Product, Reviewer

router = APIRouter(tags=["Reviewers & Products"])


def _serialize_reviewer(rv: Reviewer) -> dict:
    behav = rv.behaviour_features or {}
    susp_ratio = rv.suspicious_review_count / max(1, rv.total_reviews)
    if rv.total_reviews >= 3 and (susp_ratio >= 0.6 or behav.get("duplicate_review_count", 0) > 0):
        profile = "Elevated Activity Signal"
    elif rv.suspicious_review_count > 0:
        profile = "Mixed / Monitor"
    else:
        profile = "Standard Observed Activity"

    return {
        "id": rv.id,
        "external_reviewer_id": rv.external_reviewer_id,
        "total_reviews": rv.total_reviews,
        "average_rating": rv.average_rating,
        "average_review_length": rv.average_review_length,
        "suspicious_review_count": rv.suspicious_review_count,
        "behaviour_features": behav,
        "risk_profile": profile,
        "dataset_source": rv.dataset_source,
        "is_sample": rv.is_sample,
    }


@router.get("/reviewers")
def list_reviewers(db: Session = Depends(get_db)):
    reviewers = db.query(Reviewer).order_by(Reviewer.suspicious_review_count.desc(), Reviewer.total_reviews.desc()).all()
    return [_serialize_reviewer(rv) for rv in reviewers]


@router.get("/reviewers/{reviewer_id}")
def get_reviewer_detail(reviewer_id: str, db: Session = Depends(get_db)):
    query = db.query(Reviewer).options(joinedload(Reviewer.reviews))
    if reviewer_id.isdigit():
        rv = query.filter(Reviewer.id == int(reviewer_id)).first()
    else:
        rv = query.filter(Reviewer.external_reviewer_id == reviewer_id).first()

    if not rv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reviewer not found.")

    data = _serialize_reviewer(rv)
    data["reviews"] = [
        {
            "id": r.id,
            "external_review_id": r.external_review_id,
            "rating": r.rating,
            "sentiment": r.sentiment,
            "prediction": r.prediction,
            "risk_score": r.risk_score,
            "review_date": r.review_date.isoformat(),
            "review_text": r.review_text[:200],
        }
        for r in sorted(rv.reviews, key=lambda x: x.review_date, reverse=True)
    ]
    return data


@router.get("/products")
def list_products(db: Session = Depends(get_db)):
    products = db.query(Product).order_by(Product.suspicious_review_count.desc(), Product.total_reviews.desc()).all()
    return [
        {
            "id": p.id,
            "external_product_id": p.external_product_id,
            "product_name": p.product_name,
            "category": p.category,
            "total_reviews": p.total_reviews,
            "average_rating": p.average_rating,
            "suspicious_review_count": p.suspicious_review_count,
            "suspicious_rate": round((p.suspicious_review_count / max(1, p.total_reviews)) * 100.0, 1),
            "dataset_source": p.dataset_source,
            "is_sample": p.is_sample,
        }
        for p in products
    ]


@router.get("/products/{product_id}")
def get_product_detail(product_id: str, db: Session = Depends(get_db)):
    query = db.query(Product).options(joinedload(Product.reviews))
    if product_id.isdigit():
        p = query.filter(Product.id == int(product_id)).first()
    else:
        p = query.filter(Product.external_product_id == product_id).first()

    if not p:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")

    return {
        "id": p.id,
        "external_product_id": p.external_product_id,
        "product_name": p.product_name,
        "category": p.category,
        "total_reviews": p.total_reviews,
        "average_rating": p.average_rating,
        "suspicious_review_count": p.suspicious_review_count,
        "reviews": [
            {
                "id": r.id,
                "external_review_id": r.external_review_id,
                "rating": r.rating,
                "sentiment": r.sentiment,
                "prediction": r.prediction,
                "risk_score": r.risk_score,
                "review_date": r.review_date.isoformat(),
                "review_text": r.review_text[:200],
            }
            for r in sorted(p.reviews, key=lambda x: x.risk_score, reverse=True)
        ],
    }
