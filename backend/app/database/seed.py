"""Idempotent model evaluation sync & optional demonstration data seeder."""

import json
from pathlib import Path
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import ROOT_DIR, get_settings
from app.core.logging import logger
from app.ml.prediction import get_predictor
from app.ml.preprocessing import normalize_review_date
from app.models.entities import (
    Dataset,
    Investigation,
    InvestigationNote,
    InvestigationReview,
    ModelRun,
    Review,
)
from app.services.review_service import analyze_and_persist_review


def seed_model_runs(db: Session) -> None:
    """Sync real trained model evaluation results from ml_artifacts/evaluation_summary.json."""
    summary_path = Path(get_settings().MODEL_PATH) / "evaluation_summary.json"
    if not summary_path.exists():
        logger.warning("No evaluation_summary.json found at %s; model_runs not seeded.", summary_path)
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selected_name = summary.get("selected_model")
    dataset_name = summary.get("dataset_name", "unknown")
    model_version = summary.get("model_version", "v2.0")

    for entry in summary.get("models", []):
        m_name = entry["model_name"]
        exists = (
            db.query(ModelRun)
            .filter(
                ModelRun.model_name == m_name,
                ModelRun.model_version == model_version,
                ModelRun.dataset_name == dataset_name,
            )
            .first()
        )
        if not exists:
            metrics = dict(entry["metrics"])
            metrics["selection_rationale"] = summary.get("selection_rationale") if m_name == selected_name else None
            metrics["cross_category_generalization"] = (
                summary.get("cross_category_generalization") if m_name == selected_name else None
            )
            db.add(
                ModelRun(
                    model_name=m_name,
                    model_version=model_version,
                    dataset_name=dataset_name,
                    evaluation_metrics=metrics,
                    is_selected=(m_name == selected_name),
                )
            )
    db.commit()


def seed_demo_data(db: Session) -> None:
    """Sync model_runs and optionally seed demo reviews only if DB has zero reviews and SEED_DEMO_DATA=true."""
    seed_model_runs(db)

    if db.query(Review).count() > 0 or db.query(Dataset).count() > 0:
        return

    predictor = get_predictor()
    if not predictor.is_ready:
        logger.warning("Trained ML model unavailable; skipping demo review scoring seed.")
        return

    sample_csv = ROOT_DIR / "datasets" / "sample_reviews.csv"
    if not sample_csv.exists():
        logger.warning("Sample dataset not found at %s.", sample_csv)
        return

    logger.info("Seeding clearly labelled demonstration dataset from %s...", sample_csv)
    ds = Dataset(
        name="sample_demo",
        source_filename="sample_reviews.csv",
        total_records=0,
        duplicate_count=0,
        has_reviewer_ids=True,
        has_product_ids=True,
        has_timestamps=True,
        has_verified_purchase=True,
        has_original_labels=False,
        is_sample=True,
    )
    db.add(ds)
    db.flush()

    df = pd.read_csv(sample_csv)
    created_reviews = []

    for _, row in df.iterrows():
        dt, _ = normalize_review_date(row.get("review_date"))
        rev = analyze_and_persist_review(
            db=db,
            review_text=str(row["review_text"]),
            rating=float(row["rating"]),
            product_category=str(row["category"]),
            external_product_id=str(row["product_id"]),
            product_name=str(row["product_name"]),
            external_reviewer_id=str(row["reviewer_id"]),
            external_review_id=str(row["external_review_id"]),
            review_date=dt,
            verified_purchase=str(row["verified_purchase"]).lower() == "true",
            helpful_votes=int(row.get("helpful_votes", 0)),
            dataset_id=ds.id,
            dataset_source="sample_demo",
            is_sample=True,
            run_lime=False,
        )
        created_reviews.append(rev)

    ds.total_records = len(created_reviews)
    high_risk = [r for r in created_reviews if r.risk_score >= 60]
    if high_risk and db.query(Investigation).count() == 0:
        inv1 = Investigation(
            title="Duplicate Promotional Language Cluster (Demo Case)",
            description="Automated screening detected identical promotional reviews across multiple products.",
            status="Under Review",
            priority="High",
        )
        db.add(inv1)
        db.flush()
        for r in high_risk[:3]:
            db.add(InvestigationReview(investigation_id=inv1.id, review_id=r.id))
        db.add(
            InvestigationNote(
                investigation_id=inv1.id,
                note="Initial triage: pending human verification.",
            )
        )

    db.commit()
    logger.info("Demo seeding complete (%d demonstration reviews).", len(created_reviews))
