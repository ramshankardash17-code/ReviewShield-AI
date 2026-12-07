"""Investigation Center endpoints: cases, review links, human decisions, notes, and duplicate signals."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.database.session import get_db
from app.models.entities import Investigation, InvestigationNote, InvestigationReview, Review, Reviewer
from app.schemas.v1 import (
    InvestigationCreateRequest,
    InvestigationNoteRequest,
    InvestigationUpdateRequest,
)

router = APIRouter(prefix="/investigations", tags=["Investigations"])


def _serialize_investigation(inv: Investigation) -> dict:
    return {
        "id": inv.id,
        "title": inv.title,
        "description": inv.description,
        "status": inv.status,
        "priority": inv.priority,
        "human_decision": inv.human_decision,
        "created_at": inv.created_at.isoformat(),
        "updated_at": inv.updated_at.isoformat(),
        "review_count": len(inv.review_links),
        "reviews": [
            {
                "id": link.review.id,
                "external_review_id": link.review.external_review_id,
                "product_name": link.review.product.product_name if link.review.product else link.review.product_category,
                "reviewer_id": link.review.reviewer.external_reviewer_id if link.review.reviewer else None,
                "rating": link.review.rating,
                "original_label": link.review.original_label,
                "prediction": link.review.prediction,
                "risk_score": link.review.risk_score,
                "review_text": link.review.review_text[:200],
            }
            for link in inv.review_links
            if link.review
        ],
        "notes": [
            {
                "id": n.id,
                "note": n.note,
                "created_at": n.created_at.isoformat(),
            }
            for n in inv.notes
        ],
    }


@router.get("/signals")
def get_investigation_signals(db: Session = Depends(get_db)):
    """Return high-risk reviews, preserved duplicate groups, and real reviewer signals if available."""
    high_risk = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .filter(Review.risk_score >= 60)
        .order_by(Review.risk_score.desc())
        .limit(15)
        .all()
    )

    # Duplicate groups preserved from actual dataset
    dup_groups_q = (
        db.query(
            Review.duplicate_group_id,
            func.count(Review.id).label("cnt"),
            func.min(Review.id).label("first_id"),
            func.max(Review.id).label("last_id"),
        )
        .filter(Review.duplicate_group_id.isnot(None))
        .group_by(Review.duplicate_group_id)
        .having(func.count(Review.id) > 1)
        .order_by(func.count(Review.id).desc())
        .limit(15)
        .all()
    )

    dup_pairs = []
    for grp_id, cnt, first_id, last_id in dup_groups_q:
        r1 = db.query(Review).filter(Review.id == first_id).first()
        r2 = db.query(Review).filter(Review.id == last_id).first()
        if r1 and r2:
            dup_pairs.append(
                {
                    "review_a_id": r1.id,
                    "review_a_ext": r1.external_review_id,
                    "review_b_id": r2.id,
                    "review_b_ext": r2.external_review_id,
                    "group_count": int(cnt),
                    "similarity_score": 1.0,
                    "method": "normalized_duplicate",
                    "excerpt": r1.review_text[:140],
                }
            )

    reviewers = (
        db.query(Reviewer)
        .filter(Reviewer.total_reviews >= 2)
        .order_by(Reviewer.suspicious_review_count.desc())
        .limit(10)
        .all()
    )
    unusual_reviewers = [
        {
            "id": rv.id,
            "external_reviewer_id": rv.external_reviewer_id,
            "total_reviews": rv.total_reviews,
            "suspicious_review_count": rv.suspicious_review_count,
            "average_rating": rv.average_rating,
            "timing_pattern": (rv.behaviour_features or {}).get("timing_pattern"),
            "extreme_rating_pct": (rv.behaviour_features or {}).get("extreme_rating_pct"),
            "duplicate_review_count": (rv.behaviour_features or {}).get("duplicate_review_count"),
        }
        for rv in reviewers
        if rv.suspicious_review_count > 0 or (rv.behaviour_features or {}).get("duplicate_review_count", 0) > 0
    ]

    return {
        "high_risk_reviews": [
            {
                "id": r.id,
                "external_review_id": r.external_review_id,
                "product_name": r.product.product_name if r.product else r.product_category,
                "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else "N/A (No reviewer_id)",
                "rating": r.rating,
                "original_label": r.original_label,
                "risk_score": r.risk_score,
                "prediction": r.prediction,
                "review_text": r.review_text[:160],
            }
            for r in high_risk
        ],
        "duplicate_pairs": dup_pairs,
        "suspicious_reviewers": unusual_reviewers,
        "reviewer_signals_available": db.query(Reviewer).count() > 0,
    }


@router.get("")
def list_investigations(db: Session = Depends(get_db)):
    items = (
        db.query(Investigation)
        .options(
            joinedload(Investigation.review_links).joinedload(InvestigationReview.review).joinedload(Review.product),
            joinedload(Investigation.review_links).joinedload(InvestigationReview.review).joinedload(Review.reviewer),
            joinedload(Investigation.notes),
        )
        .order_by(Investigation.updated_at.desc())
        .all()
    )
    return [_serialize_investigation(inv) for inv in items]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_investigation(payload: InvestigationCreateRequest, db: Session = Depends(get_db)):
    inv = Investigation(
        title=payload.title.strip(),
        description=payload.description.strip() if payload.description else None,
        status="New",
        priority=payload.priority,
    )
    db.add(inv)
    db.flush()

    for rid in set(payload.review_ids):
        rev = db.query(Review).filter(Review.id == rid).first()
        if rev:
            db.add(InvestigationReview(investigation_id=inv.id, review_id=rev.id))

    if payload.initial_note and payload.initial_note.strip():
        db.add(InvestigationNote(investigation_id=inv.id, note=payload.initial_note.strip()))

    db.commit()
    return get_investigation_detail(inv.id, db)


@router.get("/{investigation_id}")
def get_investigation_detail(investigation_id: int, db: Session = Depends(get_db)):
    inv = (
        db.query(Investigation)
        .options(
            joinedload(Investigation.review_links).joinedload(InvestigationReview.review).joinedload(Review.product),
            joinedload(Investigation.review_links).joinedload(InvestigationReview.review).joinedload(Review.reviewer),
            joinedload(Investigation.notes),
        )
        .filter(Investigation.id == investigation_id)
        .first()
    )
    if not inv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation not found.")
    return _serialize_investigation(inv)


@router.patch("/{investigation_id}")
def update_investigation(
    investigation_id: int,
    payload: InvestigationUpdateRequest,
    db: Session = Depends(get_db),
):
    inv = db.query(Investigation).filter(Investigation.id == investigation_id).first()
    if not inv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation not found.")

    if payload.status is not None:
        inv.status = payload.status
    if payload.priority is not None:
        inv.priority = payload.priority
    if payload.human_decision is not None:
        inv.human_decision = payload.human_decision.strip() or None

    db.commit()
    return get_investigation_detail(inv.id, db)


@router.post("/{investigation_id}/notes", status_code=status.HTTP_201_CREATED)
def add_investigation_note(
    investigation_id: int,
    payload: InvestigationNoteRequest,
    db: Session = Depends(get_db),
):
    inv = db.query(Investigation).filter(Investigation.id == investigation_id).first()
    if not inv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation not found.")

    note = InvestigationNote(investigation_id=inv.id, note=payload.note.strip())
    db.add(note)
    db.commit()
    return get_investigation_detail(inv.id, db)
