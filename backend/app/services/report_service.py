"""ReportLab PDF and CSV investigation report generation backed by SQL aggregations."""

from datetime import datetime, timezone
import io
from typing import Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import case, func
from sqlalchemy.orm import Session, joinedload

from app.ml.prediction import get_predictor
from app.models.entities import Dataset, Investigation, ModelRun, Review


def generate_csv_report(
    db: Session,
    investigation_id: Optional[int] = None,
    dataset_id: Optional[int] = None,
    limit: int = 5000,
) -> bytes:
    """Export stored reviews (up to limit) to CSV bytes preserving original_label and prediction."""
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
        q = db.query(Review).options(joinedload(Review.product), joinedload(Review.reviewer))
        if dataset_id is not None:
            q = q.filter(Review.dataset_id == dataset_id)
        reviews = q.order_by(Review.risk_score.desc()).limit(limit).all()

    rows = [
        {
            "external_review_id": r.external_review_id,
            "dataset_id": r.dataset_id,
            "product_category": r.product_category,
            "rating": r.rating,
            "original_label": r.original_label or "",
            "prediction": r.prediction,
            "risk_score": r.risk_score,
            "model_probability": r.model_probability,
            "model_version": r.model_version,
            "sentiment": r.sentiment,
            "sentiment_score": r.sentiment_score,
            "is_duplicate": r.is_duplicate,
            "dataset_source": r.dataset_source,
            "review_text": r.review_text,
            "processed_text": r.processed_text,
            "explanation_summary": r.explanation_summary or "",
        }
        for r in reviews
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def generate_pdf_report(
    db: Session,
    title: str = "ReviewShield AI Investigation Report",
    investigation_id: Optional[int] = None,
    review_id: Optional[int] = None,
    dataset_id: Optional[int] = None,
) -> bytes:
    """Generate a structured PDF report using ReportLab from SQL-aggregated PostgreSQL records."""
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

    if dataset_id is None:
        ds = db.query(Dataset).order_by(Dataset.is_sample.asc(), Dataset.id.desc()).first()
        dataset_id = ds.id if ds else None

    clauses = [Review.dataset_id == dataset_id] if dataset_id is not None else []
    agg = (
        db.query(
            func.count(Review.id).label("total"),
            func.sum(case((Review.prediction == "Suspicious", 1), else_=0)).label("suspicious"),
            func.sum(case((Review.risk_score >= 60, 1), else_=0)).label("high_risk"),
            func.sum(case((Review.risk_score >= 80, 1), else_=0)).label("very_high"),
            func.sum(case((Review.sentiment == "Positive", 1), else_=0)).label("pos"),
            func.sum(case((Review.sentiment == "Neutral", 1), else_=0)).label("neu"),
            func.sum(case((Review.sentiment == "Negative", 1), else_=0)).label("neg"),
            func.avg(Review.risk_score).label("avg_risk"),
        )
        .filter(*clauses)
        .one()
    )

    total = int(agg.total or 0)
    suspicious = int(agg.suspicious or 0)
    high_risk = int(agg.high_risk or 0)
    very_high = int(agg.very_high or 0)
    pos, neu, neg = int(agg.pos or 0), int(agg.neu or 0), int(agg.neg or 0)
    avg_risk = round(float(agg.avg_risk or 0.0), 2)

    ds_obj = db.query(Dataset).filter(Dataset.id == dataset_id).first() if dataset_id else None
    ds_name = ds_obj.name if ds_obj else "All Datasets"

    elements.append(Paragraph("1. Dataset & Risk Summary", heading_style))
    summary_table = Table(
        [
            ["Metric", "Value", "Metric", "Value"],
            ["Total Reviews Analysed", f"{total:,}", "Suspicious Predicted", f"{suspicious:,}"],
            ["High Risk (60-100)", f"{high_risk:,}", "Very High Risk (80-100)", f"{very_high:,}"],
            ["Average Risk Score", f"{avg_risk}/100", "Dataset", ds_name[:34]],
            ["Sentiment (Pos/Neu/Neg)", f"{pos:,} / {neu:,} / {neg:,}", "Suspicious Rate", f"{(suspicious / max(1, total)) * 100:.1f}%"],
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
                elements.append(Paragraph(f"• [{note.created_at.strftime('%Y-%m-%d %H:%M')}] {note.note}", body_style))

    elements.append(Paragraph("4. Flagged Review Evidence & Explainability", heading_style))
    target_reviews = []
    if review_id is not None:
        single = db.query(Review).filter(Review.id == review_id).first()
        if single:
            target_reviews = [single]
    if not target_reviews:
        target_reviews = (
            db.query(Review)
            .filter(*clauses, (Review.prediction == "Suspicious") | (Review.risk_score >= 60))
            .order_by(Review.risk_score.desc())
            .limit(8)
            .all()
        )

    if not target_reviews:
        elements.append(Paragraph("No suspicious reviews matched the current selection.", body_style))
    else:
        for r in target_reviews:
            elements.append(
                Paragraph(
                    f"<b>{r.external_review_id}</b> | Category: {r.product_category} | "
                    f"Rating: {r.rating}/5 | Original Label: {r.original_label or 'N/A'} | "
                    f"Risk: {r.risk_score}/100 ({r.prediction}) | Sentiment: {r.sentiment}",
                    body_style,
                )
            )
            elements.append(Paragraph(f"<i>Text:</i> {r.review_text[:300]}", body_style))
            if r.explanation_summary:
                elements.append(Paragraph(f"<i>Explanation:</i> {r.explanation_summary}", body_style))
            elements.append(Spacer(1, 6))

    elements.append(Paragraph("5. Limitations & Decision-Support Disclaimer", heading_style))
    elements.append(
        Paragraph(
            "ReviewShield AI is a decision-support tool. Model probabilities and risk scores reflect statistical "
            "similarity to training patterns and linguistic signals—they do not constitute proof of fraudulent intent. "
            "Datasets lacking reviewer_id, product_id, or review_date cannot support reviewer-behaviour or network-graph claims.",
            body_style,
        )
    )

    doc.build(elements)
    return buf.getvalue()
