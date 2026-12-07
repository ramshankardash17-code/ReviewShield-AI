"""ReportLab PDF and CSV investigation report generation backed by real database records."""

from datetime import datetime, timezone
import io
from typing import Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session, joinedload

from app.ml.prediction import get_predictor
from app.models.entities import Investigation, ModelRun, Review


def generate_csv_report(db: Session, investigation_id: Optional[int] = None) -> bytes:
    """Export stored reviews (all or scoped to an investigation) to CSV bytes."""
    if investigation_id is not None:
        inv = (
            db.query(Investigation)
            .options(joinedload(Investigation.review_links))
            .filter(Investigation.id == investigation_id)
            .first()
        )
        rev_ids = [link.review_id for link in inv.review_links] if inv else []
        reviews = (
            db.query(Review)
            .options(joinedload(Review.product), joinedload(Review.reviewer))
            .filter(Review.id.in_(rev_ids))
            .all()
            if rev_ids
            else []
        )
    else:
        reviews = (
            db.query(Review)
            .options(joinedload(Review.product), joinedload(Review.reviewer))
            .order_by(Review.risk_score.desc())
            .all()
        )

    rows = [
        {
            "external_review_id": r.external_review_id,
            "reviewer_id": r.reviewer.external_reviewer_id if r.reviewer else "",
            "product_id": r.product.external_product_id if r.product else "",
            "product_name": r.product.product_name if r.product else "",
            "category": r.product.category if r.product else "",
            "rating": r.rating,
            "verified_purchase": r.verified_purchase,
            "sentiment": r.sentiment,
            "sentiment_score": r.sentiment_score,
            "prediction": r.prediction,
            "risk_score": r.risk_score,
            "model_probability": r.model_probability,
            "model_version": r.model_version,
            "dataset_source": r.dataset_source,
            "review_date": r.review_date.isoformat(),
            "review_text": r.review_text,
            "explanation_summary": r.explanation_summary or "",
        }
        for r in reviews
    ]
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def generate_pdf_report(
    db: Session,
    title: str = "ReviewShield AI Investigation Report",
    investigation_id: Optional[int] = None,
    review_id: Optional[int] = None,
) -> bytes:
    """Generate a structured PDF report using ReportLab from actual database records."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )

    elements = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elements.append(Paragraph(title, styles["Title"]))
    elements.append(Paragraph(f"Generated: {now_str}", body_style))
    elements.append(Spacer(1, 10))

    # Dataset Summary from PostgreSQL
    all_reviews = (
        db.query(Review)
        .options(joinedload(Review.product), joinedload(Review.reviewer))
        .order_by(Review.risk_score.desc())
        .all()
    )
    total = len(all_reviews)
    suspicious = sum(1 for r in all_reviews if r.prediction == "Suspicious")
    high_risk = sum(1 for r in all_reviews if r.risk_score >= 60)
    very_high = sum(1 for r in all_reviews if r.risk_score >= 80)
    pos = sum(1 for r in all_reviews if r.sentiment == "Positive")
    neu = sum(1 for r in all_reviews if r.sentiment == "Neutral")
    neg = sum(1 for r in all_reviews if r.sentiment == "Negative")
    avg_risk = round(sum(r.risk_score for r in all_reviews) / total, 2) if total else 0.0
    sources = sorted({r.dataset_source for r in all_reviews}) or ["None"]

    elements.append(Paragraph("1. Dataset & Risk Summary", heading_style))
    summary_table = Table(
        [
            ["Metric", "Value", "Metric", "Value"],
            ["Total Reviews Analysed", str(total), "Suspicious Reviews", str(suspicious)],
            ["High Risk (60-79+)", str(high_risk), "Very High Risk (80-100)", str(very_high)],
            ["Average Risk Score", f"{avg_risk}/100", "Dataset Sources", ", ".join(sources)],
            ["Sentiment (Pos/Neu/Neg)", f"{pos} / {neu} / {neg}", "Detection Rate", f"{(suspicious / max(1, total)) * 100:.1f}%"],
        ],
        colWidths=[1.7 * inch, 1.6 * inch, 1.7 * inch, 1.9 * inch],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(summary_table)

    # ML Model Information
    elements.append(Paragraph("2. Machine Learning Model Information", heading_style))
    predictor = get_predictor()
    status = predictor.get_status()
    selected_run = db.query(ModelRun).filter(ModelRun.is_selected.is_(True)).order_by(ModelRun.created_at.desc()).first()
    if status["model_available"]:
        metrics_line = ""
        if selected_run and selected_run.evaluation_metrics:
            em = selected_run.evaluation_metrics
            metrics_line = (
                f" | Accuracy: {em.get('accuracy')}, Precision: {em.get('precision')}, "
                f"Recall: {em.get('recall')}, F1: {em.get('f1')}, ROC-AUC: {em.get('roc_auc')}"
            )
        elements.append(
            Paragraph(
                f"Active Model: <b>{status['model_name']}</b> ({status['model_version']}) "
                f"trained on {status['dataset_name']}{metrics_line}.",
                body_style,
            )
        )
    else:
        elements.append(Paragraph("No trained ML artifact loaded at report generation time.", body_style))

    # Selected Investigation Details
    if investigation_id is not None:
        inv = (
            db.query(Investigation)
            .options(joinedload(Investigation.notes), joinedload(Investigation.review_links))
            .filter(Investigation.id == investigation_id)
            .first()
        )
        if inv:
            elements.append(Paragraph("3. Investigation Case & Analyst Notes", heading_style))
            elements.append(
                Paragraph(
                    f"<b>Case #{inv.id}: {inv.title}</b> | Status: {inv.status} | Priority: {inv.priority} | "
                    f"Human Decision: {inv.human_decision or 'Pending'}",
                    body_style,
                )
            )
            if inv.description:
                elements.append(Paragraph(inv.description, body_style))
            for note in inv.notes:
                elements.append(
                    Paragraph(
                        f"• [{note.created_at.strftime('%Y-%m-%d %H:%M')}] {note.note}",
                        body_style,
                    )
                )

    # Selected or Top Suspicious Reviews
    elements.append(Paragraph("4. Flagged Review Evidence & Explainability", heading_style))
    target_reviews = []
    if review_id is not None:
        single = next((r for r in all_reviews if r.id == review_id), None)
        if single:
            target_reviews = [single]
    if not target_reviews:
        target_reviews = [r for r in all_reviews if r.prediction == "Suspicious" or r.risk_score >= 60][:8]

    if not target_reviews:
        elements.append(Paragraph("No suspicious reviews matched the current selection.", body_style))
    else:
        for r in target_reviews:
            prod_name = r.product.product_name if r.product else "Unknown"
            rev_ext = r.reviewer.external_reviewer_id if r.reviewer else "Unknown"
            elements.append(
                Paragraph(
                    f"<b>{r.external_review_id}</b> | Product: {prod_name} | Reviewer: {rev_ext} | "
                    f"Rating: {r.rating}/5 | Risk: {r.risk_score}/100 ({r.prediction}) | Sentiment: {r.sentiment}",
                    body_style,
                )
            )
            elements.append(Paragraph(f"<i>Text:</i> {r.review_text[:300]}", body_style))
            if r.explanation_summary:
                elements.append(Paragraph(f"<i>Explanation:</i> {r.explanation_summary}", body_style))
            elements.append(Spacer(1, 6))

    # Disclaimer & Limitations
    elements.append(Paragraph("5. Limitations & Decision-Support Disclaimer", heading_style))
    elements.append(
        Paragraph(
            "ReviewShield AI is a decision-support tool. Model probabilities and risk scores reflect statistical "
            "similarity to training patterns, linguistic signals, and observable activity—they do not constitute proof "
            "of fraudulent intent or reviewer identity. All moderation actions require independent human verification.",
            body_style,
        )
    )

    doc.build(elements)
    return buf.getvalue()
