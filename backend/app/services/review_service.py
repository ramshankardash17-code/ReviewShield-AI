"""Core review ingestion, scoring, dataset registration, and chunked CSV bulk processing."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import logger
from app.ml.feature_engineering import compute_reviewer_behaviour_features
from app.ml.prediction import get_predictor
from app.ml.preprocessing import clean_review_text, normalize_review_date, text_fingerprint
from app.ml.similarity import find_similar_reviews_for_target
from app.models.entities import Batch, Dataset, Product, Review, Reviewer, ReviewSimilarity


def get_or_create_product(
    db: Session,
    external_product_id: str,
    product_name: Optional[str] = None,
    category: Optional[str] = None,
    dataset_source: str = "manual_analysis",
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
    dataset_source: str = "manual_analysis",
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


def refresh_product_stats(db: Session, product: Optional[Product]) -> None:
    """Recompute product aggregate metrics from persisted reviews."""
    if product is None:
        return
    revs = db.query(Review).filter(Review.product_id == product.id).all()
    product.total_reviews = len(revs)
    product.average_rating = round(sum(r.rating for r in revs) / len(revs), 2) if revs else 0.0
    product.suspicious_review_count = sum(1 for r in revs if r.prediction == "Suspicious")


def analyze_and_persist_review(
    db: Session,
    review_text: str,
    rating: float,
    product_category: str = "General",
    external_product_id: Optional[str] = None,
    product_name: Optional[str] = None,
    external_reviewer_id: Optional[str] = None,
    external_review_id: Optional[str] = None,
    review_date: Optional[datetime] = None,
    verified_purchase: Optional[bool] = None,
    helpful_votes: int = 0,
    batch_id: Optional[int] = None,
    dataset_id: Optional[int] = None,
    dataset_source: str = "manual_analysis",
    is_sample: bool = False,
    original_label: Optional[str] = None,
    run_lime: bool = True,
    candidate_corpus: Optional[List[Tuple[int, str]]] = None,
) -> Review:
    """
    Run ML + similarity + sentiment + explainability and persist the review.
    Never invents product_id, reviewer_id, or review_date when not supplied.
    """
    predictor = get_predictor()
    if not predictor.is_ready:
        raise RuntimeError("Trained ML model is unavailable. Run scripts/train_models.py first.")

    settings = get_settings()
    product = (
        get_or_create_product(
            db,
            external_product_id=external_product_id,
            product_name=product_name,
            category=product_category,
            dataset_source=dataset_source,
            is_sample=is_sample,
        )
        if external_product_id and external_product_id.strip()
        else None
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
    existing_behav = refresh_reviewer_stats(db, reviewer) if reviewer else None

    if candidate_corpus is None:
        recent_rows = (
            db.query(Review.id, Review.review_text)
            .order_by(Review.id.desc())
            .limit(300)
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
        product_category=product_category or "General",
        verified_purchase=bool(verified_purchase) if verified_purchase is not None else False,
        similarity_matches=sim_matches,
        reviewer_behaviour=existing_behav,
        run_lime=run_lime,
    )

    fp = text_fingerprint(review_text)
    is_dup = bool(sim_matches and sim_matches[0]["similarity_score"] >= 0.99)

    review = Review(
        external_review_id=ext_rev_id,
        dataset_id=dataset_id,
        reviewer_id=reviewer.id if reviewer else None,
        product_id=product.id if product else None,
        batch_id=batch_id,
        product_category=(product_category or "General").strip(),
        review_text=review_text.strip(),
        processed_text=result["processed_text"],
        rating=float(rating),
        review_date=review_date,
        verified_purchase=verified_purchase,
        helpful_votes=int(helpful_votes),
        sentiment=result["sentiment"],
        sentiment_score=result["sentiment_score"],
        original_label=original_label,
        prediction=result["prediction"],
        risk_score=result["risk_score"],
        model_probability=result["model_probability"],
        model_version=result["model_version"],
        explanation_summary=result["explanation_summary"],
        explanation_details=result["explanation_details"],
        is_duplicate=is_dup,
        duplicate_group_id=fp[:16] if is_dup else None,
        dataset_source=dataset_source,
        is_sample=is_sample,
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


def _parse_bool_optional(val: Any) -> Optional[bool]:
    if val is None or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y", "verified"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    return None


def process_csv_upload_in_chunks(
    db: Session,
    file_path: str,
    filename: str,
    dataset_name: str,
    column_mapping: Optional[Dict[str, str]] = None,
    label_mapping: Optional[Dict[str, str]] = None,
    chunk_size: int = 500,
) -> Batch:
    """
    Process an uploaded CSV file in memory-safe chunks, creating a Dataset record
    and preserving duplicate text records (flagged via is_duplicate) without deleting them
    and without fabricating missing reviewer_id, product_id, or review_date columns.
    """
    settings = get_settings()
    predictor = get_predictor()
    if not predictor.is_ready:
        raise RuntimeError("Trained ML model is unavailable. Run scripts/train_models.py first.")

    mapping = {k.strip(): v.strip() for k, v in (column_mapping or {}).items() if v and v.strip()}
    rename_map = {csv_col.lower().replace(" ", "_"): canon for canon, csv_col in mapping.items()}
    lbl_map = label_mapping or settings.label_mapping_dict

    # Inspect header to detect genuine schema capabilities
    head_df = pd.read_csv(file_path, nrows=5, dtype=str, keep_default_na=False)
    norm_cols = [str(c).strip().lower().replace(" ", "_") for c in head_df.columns]
    mapped_cols = {rename_map.get(c, c) for c in norm_cols}

    has_reviewer_ids = "reviewer_id" in mapped_cols
    has_product_ids = "product_id" in mapped_cols
    has_timestamps = "review_date" in mapped_cols
    has_verified = "verified_purchase" in mapped_cols
    has_orig_labels = ("original_label" in mapped_cols) or ("label" in mapped_cols)

    ds_name = (dataset_name.strip() or Path(filename).stem).strip()
    unique_ds_name = ds_name
    if db.query(Dataset).filter(Dataset.name == unique_ds_name).first():
        unique_ds_name = f"{ds_name}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    dataset = Dataset(
        name=unique_ds_name,
        source_filename=filename,
        has_reviewer_ids=has_reviewer_ids,
        has_product_ids=has_product_ids,
        has_timestamps=has_timestamps,
        has_verified_purchase=has_verified,
        has_original_labels=has_orig_labels,
        label_mapping=lbl_map,
        is_sample=False,
    )
    db.add(dataset)
    db.flush()

    batch = Batch(
        dataset_id=dataset.id,
        filename=filename,
        dataset_name=unique_ds_name,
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

    seen_fps: Counter = Counter()

    try:
        for chunk_df in pd.read_csv(file_path, chunksize=chunk_size, dtype=str, keep_default_na=False):
            chunk_df.columns = [str(c).strip().lower().replace(" ", "_") for c in chunk_df.columns]
            if rename_map:
                chunk_df = chunk_df.rename(columns=rename_map)

            valid_records: List[Dict[str, Any]] = []
            for _, row in chunk_df.iterrows():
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

                dt = None
                if has_timestamps and str(row.get("review_date", "")).strip():
                    dt, date_err = normalize_review_date(row.get("review_date"))
                    if date_err is not None:
                        failed_rows += 1
                        errors.append({"row": row_num, "reason": date_err})
                        continue

                category = str(row.get("product_category") or row.get("category") or "General").strip() or "General"
                orig_label = str(row.get("original_label") or row.get("label") or "").strip().upper() or None
                ext_rev_id = str(row.get("review_id") or row.get("external_review_id") or "").strip()
                if not ext_rev_id:
                    ext_rev_id = f"DS{dataset.id}-{row_num:06d}"

                ext_prod_id = str(row.get("product_id") or "").strip() or None
                prod_name = str(row.get("product_name") or ext_prod_id or "").strip() or None
                ext_reviewer_id = str(row.get("reviewer_id") or "").strip() or None
                verified = _parse_bool_optional(row.get("verified_purchase"))
                try:
                    helpful = int(float(row.get("helpful_votes") or 0))
                except ValueError:
                    helpful = 0

                fp = text_fingerprint(raw_text)
                seen_fps[fp] += 1
                is_dup = seen_fps[fp] > 1
                if is_dup:
                    duplicate_rows += 1

                valid_records.append(
                    {
                        "external_review_id": ext_rev_id,
                        "dataset_id": dataset.id,
                        "batch_id": batch.id,
                        "product_category": category,
                        "review_text": raw_text,
                        "rating": rating,
                        "review_date": dt,
                        "verified_purchase": verified,
                        "helpful_votes": helpful,
                        "original_label": orig_label,
                        "is_duplicate": is_dup,
                        "duplicate_group_id": fp[:16],
                        "ext_prod_id": ext_prod_id,
                        "prod_name": prod_name,
                        "ext_reviewer_id": ext_reviewer_id,
                        "dataset_source": unique_ds_name,
                        "is_sample": False,
                    }
                )

            if not valid_records:
                continue

            # Vectorized scoring for the chunk
            scored = predictor.predict_batch_fast(
                texts=[r["review_text"] for r in valid_records],
                ratings=[r["rating"] for r in valid_records],
                categories=[r["product_category"] for r in valid_records],
            )

            product_cache: Dict[str, int] = {}
            reviewer_cache: Dict[str, int] = {}
            mappings_to_insert: List[Dict[str, Any]] = []

            for rec, pred in zip(valid_records, scored):
                pid = None
                if rec["ext_prod_id"]:
                    if rec["ext_prod_id"] not in product_cache:
                        p = get_or_create_product(
                            db,
                            external_product_id=rec["ext_prod_id"],
                            product_name=rec["prod_name"],
                            category=rec["product_category"],
                            dataset_source=unique_ds_name,
                        )
                        product_cache[rec["ext_prod_id"]] = p.id
                    pid = product_cache[rec["ext_prod_id"]]

                rid = None
                if rec["ext_reviewer_id"]:
                    if rec["ext_reviewer_id"] not in reviewer_cache:
                        rv = get_or_create_reviewer(
                            db,
                            external_reviewer_id=rec["ext_reviewer_id"],
                            dataset_source=unique_ds_name,
                        )
                        reviewer_cache[rec["ext_reviewer_id"]] = rv.id
                    rid = reviewer_cache[rec["ext_reviewer_id"]]

                mappings_to_insert.append(
                    {
                        "external_review_id": rec["external_review_id"],
                        "dataset_id": dataset.id,
                        "reviewer_id": rid,
                        "product_id": pid,
                        "batch_id": batch.id,
                        "product_category": rec["product_category"],
                        "review_text": rec["review_text"],
                        "processed_text": pred["processed_text"],
                        "rating": rec["rating"],
                        "review_date": rec["review_date"],
                        "verified_purchase": rec["verified_purchase"],
                        "helpful_votes": rec["helpful_votes"],
                        "sentiment": pred["sentiment"],
                        "sentiment_score": pred["sentiment_score"],
                        "original_label": rec["original_label"],
                        "prediction": pred["prediction"],
                        "risk_score": pred["risk_score"],
                        "model_probability": pred["model_probability"],
                        "model_version": pred["model_version"],
                        "explanation_summary": (
                            f"Predicted {pred['prediction']} (risk {pred['risk_score']}/100, probability {pred['model_probability']:.2f}) "
                            f"for {rec['product_category']} ({rec['rating']}★)."
                        ),
                        "is_duplicate": rec["is_duplicate"],
                        "duplicate_group_id": rec["duplicate_group_id"],
                        "dataset_source": unique_ds_name,
                        "is_sample": False,
                        "created_at": datetime.now(timezone.utc),
                    }
                )
                processed_rows += 1
                if pred["prediction"] == "Suspicious":
                    suspicious_count += 1

            db.bulk_insert_mappings(Review, mappings_to_insert)
            db.commit()

            for pid in set(product_cache.values()):
                refresh_product_stats(db, db.query(Product).filter(Product.id == pid).first())
            for rid in set(reviewer_cache.values()):
                refresh_reviewer_stats(db, db.query(Reviewer).filter(Reviewer.id == rid).first())
            db.commit()

    except Exception as exc:
        batch.status = "failed"
        batch.error_details = errors[:50] + [{"row": 0, "reason": f"CSV parsing error: {str(exc)}"}]
        db.commit()
        raise

    dataset.total_records = processed_rows
    dataset.duplicate_count = duplicate_rows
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


def import_actual_dataset_csv(
    db: Session,
    csv_path: Path,
    dataset_name: str = "Fake Reviews Dataset (40,432)",
    replace_existing: bool = True,
) -> Dataset:
    """
    Import all records from datasets/fake reviews dataset.csv into PostgreSQL
    under a registered Dataset record, preserving duplicates and original labels
    without fabricating reviewer_id, product_id, or review_date.
    """
    if replace_existing:
        logger.info("Clearing prior datasets/reviews/demo records before importing actual dataset...")
        db.query(ReviewSimilarity).delete()
        db.query(Review).delete()
        db.query(Batch).delete()
        db.query(Dataset).delete()
        db.query(Reviewer).delete()
        db.query(Product).delete()
        db.commit()

    batch = process_csv_upload_in_chunks(
        db=db,
        file_path=str(csv_path),
        filename=csv_path.name,
        dataset_name=dataset_name,
        column_mapping={
            "product_category": "category",
            "rating": "rating",
            "original_label": "label",
            "review_text": "text_",
        },
        chunk_size=2000,
    )
    dataset = db.query(Dataset).filter(Dataset.id == batch.dataset_id).first()
    logger.info(
        "Imported actual dataset '%s': %d rows (%d duplicates flagged, %d suspicious predicted).",
        dataset.name,
        dataset.total_records,
        dataset.duplicate_count,
        batch.suspicious_count,
    )
    return dataset
