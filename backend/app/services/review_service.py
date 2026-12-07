"""Core review ingestion, scoring, reviewer aggregation, and chunked CSV bulk processing."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import uuid

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.ml.feature_engineering import compute_reviewer_behaviour_features
from app.ml.prediction import get_predictor
from app.ml.preprocessing import clean_review_text, normalize_review_date
from app.ml.similarity import find_similar_reviews_for_target
from app.models.entities import Batch, Product, Review, Reviewer, ReviewSimilarity


def get_or_create_product(
    db: Session,
    external_product_id: str,
    product_name: Optional[str] = None,
    category: Optional[str] = None,
    dataset_source: str = "manual_input",
    is_sample: bool = False,
) -> Product:
    ext_id = external_product_id.strip()
    prod = db.query(Product).filter(Product.external_product_id == ext_id).first()
    if not prod:
        prod = Product(
            external_product_id=ext_id,
            product_name=(product_name or ext_id).strip(),
            category=(category or "General").strip(),
            dataset_source=dataset_source,
            is_sample=is_sample,
        )
        db.add(prod)
        db.flush()
    return prod


def get_or_create_reviewer(
    db: Session,
    external_reviewer_id: str,
    dataset_source: str = "manual_input",
    is_sample: bool = False,
) -> Reviewer:
    ext_id = external_reviewer_id.strip()
    rev = db.query(Reviewer).filter(Reviewer.external_reviewer_id == ext_id).first()
    if not rev:
        rev = Reviewer(
            external_reviewer_id=ext_id,
            dataset_source=dataset_source,
            is_sample=is_sample,
        )
        db.add(rev)
        db.flush()
    return rev


def refresh_reviewer_stats(db: Session, reviewer: Optional[Reviewer]) -> Dict[str, Any]:
    """Recompute observable reviewer behaviour features from persisted reviews."""
    if reviewer is None:
        return compute_reviewer_behaviour_features([])
    revs = db.query(Review).filter(Review.reviewer_id == reviewer.id).all()
    payload = [
        {
            "rating": r.rating,
            "review_text": r.review_text,
            "review_date": r.review_date,
            "product_id": r.product_id,
        }
        for r in revs
    ]
    behav = compute_reviewer_behaviour_features(payload)
    reviewer.total_reviews = behav["total_reviews"]
    reviewer.average_rating = behav["average_rating"]
    reviewer.average_review_length = behav["average_review_length"]
    reviewer.suspicious_review_count = sum(1 for r in revs if r.prediction == "Suspicious")
    reviewer.behaviour_features = behav
    return behav


def refresh_product_stats(db: Session, product: Product) -> None:
    """Recompute product aggregate metrics from persisted reviews."""
    revs = db.query(Review).filter(Review.product_id == product.id).all()
    product.total_reviews = len(revs)
    product.average_rating = round(sum(r.rating for r in revs) / len(revs), 2) if revs else 0.0
    product.suspicious_review_count = sum(1 for r in revs if r.prediction == "Suspicious")


def analyze_and_persist_review(
    db: Session,
    review_text: str,
    rating: float,
    external_product_id: str,
    product_name: Optional[str] = None,
    category: Optional[str] = None,
    external_reviewer_id: Optional[str] = None,
    external_review_id: Optional[str] = None,
    review_date: Optional[datetime] = None,
    verified_purchase: bool = False,
    helpful_votes: int = 0,
    batch_id: Optional[int] = None,
    dataset_source: str = "manual_analysis",
    is_sample: bool = False,
    ground_truth_label: Optional[str] = None,
    run_lime: bool = True,
    candidate_corpus: Optional[List[Tuple[int, str]]] = None,
) -> Review:
    """Run ML + similarity + sentiment + explainability and persist the review and links."""
    predictor = get_predictor()
    if not predictor.is_ready:
        raise RuntimeError("Trained ML model is unavailable. Run scripts/train_models.py first.")

    settings = get_settings()
    product = get_or_create_product(
        db,
        external_product_id=external_product_id,
        product_name=product_name,
        category=category,
        dataset_source=dataset_source,
        is_sample=is_sample,
    )
    reviewer = (
        get_or_create_reviewer(
            db,
            external_reviewer_id=external_reviewer_id,
            dataset_source=dataset_source,
            is_sample=is_sample,
        )
        if external_reviewer_id and external_reviewer_id.strip()
        else None
    )

    ext_rev_id = (external_review_id or f"REV-{uuid.uuid4().hex[:10].upper()}").strip()
    dt = review_date or datetime.now(timezone.utc)

    # Gather prior reviewer history if available
    existing_behav = refresh_reviewer_stats(db, reviewer) if reviewer else None

    if candidate_corpus is None:
        recent_rows = (
            db.query(Review.id, Review.review_text)
            .order_by(Review.id.desc())
            .limit(400)
            .all()
        )
        candidate_corpus = [(row.id, row.review_text) for row in recent_rows]

    sim_matches = find_similar_reviews_for_target(
        target_review_id=-1,
        target_text=review_text,
        candidate_reviews=candidate_corpus,
        threshold=settings.SIMILARITY_THRESHOLD,
    )

    result = predictor.analyze_review(
        review_text=review_text,
        rating=float(rating),
        verified_purchase=bool(verified_purchase),
        similarity_matches=sim_matches,
        reviewer_behaviour=existing_behav,
        run_lime=run_lime,
    )

    review = Review(
        external_review_id=ext_rev_id,
        reviewer_id=reviewer.id if reviewer else None,
        product_id=product.id,
        batch_id=batch_id,
        review_text=review_text.strip(),
        processed_text=result["processed_text"],
        rating=float(rating),
        review_date=dt,
        verified_purchase=bool(verified_purchase),
        helpful_votes=int(helpful_votes),
        sentiment=result["sentiment"],
        sentiment_score=result["sentiment_score"],
        prediction=result["prediction"],
        risk_score=result["risk_score"],
        model_probability=result["model_probability"],
        model_version=result["model_version"],
        explanation_summary=result["explanation_summary"],
        explanation_details=result["explanation_details"],
        dataset_source=dataset_source,
        is_sample=is_sample,
        ground_truth_label=ground_truth_label,
    )
    db.add(review)
    db.flush()

    for m in sim_matches[:5]:
        db.add(
            ReviewSimilarity(
                review_id=review.id,
                similar_review_id=m["similar_review_id"],
                similarity_score=m["similarity_score"],
                method=m["method"],
            )
        )

    refresh_reviewer_stats(db, reviewer)
    refresh_product_stats(db, product)
    return review


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    return s in {"1", "true", "yes", "y", "verified"}


def process_csv_upload_in_chunks(
    db: Session,
    file_path: str,
    filename: str,
    dataset_name: str,
    column_mapping: Optional[Dict[str, str]] = None,
    chunk_size: int = 100,
) -> Batch:
    """
    Process an uploaded CSV file in chunks for memory efficiency on Render free tier.
    Validates rows, reports exact row failures, detects duplicates, and persists valid rows.
    """
    predictor = get_predictor()
    if not predictor.is_ready:
        raise RuntimeError("Trained ML model is unavailable. Run scripts/train_models.py first.")

    mapping = {k.strip(): v.strip() for k, v in (column_mapping or {}).items() if v and v.strip()}
    # Invert mapping if user provided {canonical: csv_col} -> rename csv_col -> canonical
    rename_map = {csv_col: canon for canon, csv_col in mapping.items()}

    batch = Batch(
        filename=filename,
        dataset_name=dataset_name.strip() or filename,
        status="processing",
    )
    db.add(batch)
    db.flush()

    total_rows = 0
    processed_rows = 0
    failed_rows = 0
    duplicate_rows = 0
    suspicious_count = 0
    errors: List[Dict[str, Any]] = []

    existing_ext_ids = {
        row[0] for row in db.query(Review.external_review_id).all()
    }
    recent_rows = db.query(Review.id, Review.review_text).order_by(Review.id.desc()).limit(300).all()
    candidate_corpus = [(r.id, r.review_text) for r in recent_rows]

    seen_in_file_ids = set()
    seen_texts = {clean_review_text(t) for _, t in candidate_corpus}

    try:
        for chunk_df in pd.read_csv(file_path, chunksize=chunk_size, dtype=str, keep_default_na=False):
            # Normalize column names
            chunk_df.columns = [str(c).strip().lower().replace(" ", "_") for c in chunk_df.columns]
            if rename_map:
                norm_rename = {k.strip().lower().replace(" ", "_"): v for k, v in rename_map.items()}
                chunk_df = chunk_df.rename(columns=norm_rename)

            for idx, row in chunk_df.iterrows():
                total_rows += 1
                row_num = total_rows

                raw_text = str(row.get("review_text") or row.get("text") or row.get("text_") or "").strip()
                if len(raw_text) < 3:
                    failed_rows += 1
                    errors.append({"row": row_num, "reason": "Missing or too-short review_text"})
                    continue

                raw_rating = row.get("rating", "")
                try:
                    rating = float(raw_rating)
                    if rating < 1.0 or rating > 5.0:
                        raise ValueError("out of range")
                except (TypeError, ValueError):
                    failed_rows += 1
                    errors.append({"row": row_num, "reason": f"Invalid rating '{raw_rating}' (expected 1.0-5.0)"})
                    continue

                dt, date_err = normalize_review_date(row.get("review_date"))
                if date_err is not None:
                    failed_rows += 1
                    errors.append({"row": row_num, "reason": date_err})
                    continue

                ext_rev_id = str(row.get("review_id") or row.get("external_review_id") or "").strip()
                if not ext_rev_id:
                    ext_rev_id = f"BATCH-{batch.id}-{row_num:05d}"

                if ext_rev_id in existing_ext_ids or ext_rev_id in seen_in_file_ids:
                    duplicate_rows += 1
                    errors.append({"row": row_num, "reason": f"Duplicate review_id '{ext_rev_id}' skipped"})
                    continue

                cleaned = clean_review_text(raw_text)
                if cleaned in seen_texts:
                    duplicate_rows += 1

                category = str(row.get("category") or "General").strip()
                ext_prod_id = str(row.get("product_id") or f"CAT-{category.upper()}").strip()
                prod_name = str(row.get("product_name") or category).strip()
                ext_reviewer_id = str(row.get("reviewer_id") or "").strip() or None
                gt_label = str(row.get("label") or "").strip() or None
                verified = _parse_bool(row.get("verified_purchase", False))
                try:
                    helpful = int(float(row.get("helpful_votes") or 0))
                except ValueError:
                    helpful = 0

                review = analyze_and_persist_review(
                    db=db,
                    review_text=raw_text,
                    rating=rating,
                    external_product_id=ext_prod_id,
                    product_name=prod_name,
                    category=category,
                    external_reviewer_id=ext_reviewer_id,
                    external_review_id=ext_rev_id,
                    review_date=dt,
                    verified_purchase=verified,
                    helpful_votes=helpful,
                    batch_id=batch.id,
                    dataset_source=batch.dataset_name,
                    is_sample=False,
                    ground_truth_label=gt_label,
                    run_lime=False,  # Keep bulk chunk processing fast on free CPU
                    candidate_corpus=candidate_corpus,
                )

                seen_in_file_ids.add(ext_rev_id)
                existing_ext_ids.add(ext_rev_id)
                seen_texts.add(cleaned)
                candidate_corpus.append((review.id, review.review_text))
                processed_rows += 1
                if review.prediction == "Suspicious":
                    suspicious_count += 1

            db.commit()
    except Exception as exc:
        batch.status = "failed"
        batch.error_details = errors[:50] + [{"row": 0, "reason": f"CSV parsing error: {str(exc)}"}]
        db.commit()
        raise

    batch.total_rows = total_rows
    batch.processed_rows = processed_rows
    batch.failed_rows = failed_rows
    batch.duplicate_rows = duplicate_rows
    batch.suspicious_count = suspicious_count
    batch.status = "completed" if failed_rows == 0 else ("partial" if processed_rows > 0 else "failed")
    batch.error_details = errors[:100]
    db.commit()
    db.refresh(batch)
    return batch
